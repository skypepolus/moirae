# Performance

This document records measured performance work across Moirae's native Metal
engines and the optimizations worth pursuing next. Results are specific to the
hardware and prompts stated below; they are not general model rankings.

## Test setup and caveats

- **Hardware:** Apple M5 Max.
- **Configurations:** separate AOT FP16, Q8_0, and Q4_K_M Qwen backend builds;
  the direct-read experiment below used FP16 weights.
- **Metrics:** prefill throughput and TTFT are measured by the backend; decode
  throughput is measured separately.
- **Evidence policy:** numbers are historical snapshots of the named run and
  code state, not current universal results. Later kernel, compiler, weight, or
  thermal conditions can supersede them.
- Runs can vary with GPU clock, thermal state, prompt length, and startup state.
  Treat small changes from separate runs as indicative, not definitive.
- Unless stated otherwise, generated-token counts can differ because generation
  ends at EOS. Decode comparisons with different token counts are not paired.

## Results

### Muse Glimmer 1.5 Q4_K short-context decode

The text backend reads the pinned Muse AOT's 15.7 GB of Q4_K weights plus a
small amount of mixed FP16 K/V cache on decode. On the 40-core M5 Max,
with the default Muse sampling settings
(`temperature=1`, `top-k=64`, `top-p=0.95`), a fresh 142-token "Hello" prompt
and 64 generated tokens measured:

| Build | Tokens/s | Modeled bandwidth (GiB/s) |
| --- | ---: | ---: |
| Initial backend | 28.46 | 417.8 |
| Fused sandwich norms | 30.79 | 452.0 |
| Muse-only Q4_K GEMV + one-pass top-k sampler, run 1 | 31.62 | 464.1 |
| Run 2 | 31.63 | 464.3 |
| Run 3 | 31.58 | 463.5 |

These historical measurements (median 31.62 tok/s) predate the Q/K rotary,
normalization synchronization and prefill fixes. They measure speed, not
correct generation. The backend's aggregate estimate divides bytes by
2^30, so its printed GB/s is not directly comparable to a decimal GB/s rating.

With the fixes, three fresh sessions at the same 142 + 64 token counts ran
at **32.03, 31.92 and 31.90 tok/s** (median 31.92). The previous build ran at
31.89, 31.89 and 31.47 tok/s in the same comparison, but produced malformed
headers in two runs. The builds ran in alternating order by pair with six
seconds between runs; sampled tokens differ. These are burst results, not a
claim about sustained or 1M-token throughput.

The sandwich kernel combines post-sub-layer normalization, residual addition
and the next normalization in one
1,024-thread decode dispatch. The Muse-only GEMV compiles away the generic Q6_K
branch and keeps the final LM-head binding at a Metal buffer offset. The
top-k sampler now derives the maximum from its already-sorted candidate list,
eliminating a second scan of the 202,048 logits.

The full-size smoke checks finite results, compares the specialized GEMV
byte-for-byte with the generic Q4_K kernel and compares split and flash
attention in separate buffers. The tiny forward tests use a NumPy reference;
`make test_muse_oracle` checks the real model against Hugging Face captures.

### Muse Glimmer 1.5 KIVI-8 G128

Apple M5 Max, 128 GiB, 2026-12-28. Both profiles used the same Q4_K assets,
greedy decoding, 2,048-token prefill chunks and 64 generated tokens. The 13
global layers use 13 KiB per position in FP16 or 6,864 bytes per packed
position including scales. Including fixed tails and local rings, capacity
at 1,048,576 positions is 14,040,432,640 vs 7,280,918,528 bytes (-48.1%).

| Prompt | Profile | Prefill (s) | Decode (tok/s) | Checkpoint (MiB) | RSS (MiB) | Footprint (MiB) | Thermal before/after |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 8,300 | FP16 | 38.67 | 29.04 | 184.24 | 15.03 | 541.03 | 0/0 |
| 8,300 | KIVI | 38.44 | 28.92 | 134.09 | 15.17 | 541.08 | 0/0 |
| 32,744 | KIVI | 179.72 | 22.08 | 294.13 | 15.28 | 541.09 | 0/0 |
| 32,744 | FP16 | 158.39 | 26.49 | 494.51 | 15.22 | 541.13 | 0/2 |
| 32,744 | FP16 | 159.58 | 25.70 | 494.51 | 15.25 | 541.17 | 0/2 |
| 32,744 | KIVI | 158.06 | 27.00 | 294.13 | 15.34 | 541.13 | 2/2 |

Fresh sessions per run, 45 seconds between profiles within a pair. The
prompts contained 430 or 1,788 synthetic station records and a request for
a report. `MOIRAE_HISTORY_CHECKPOINT_TOKENS=1048576` deferred the first
save to shutdown. RSS (`ps`) and macOS `footprint` were sampled after
decoding, before that save. Checkpoint size counts allocated filesystem
blocks (`st_blocks * 512`) of `attention.kv` plus `mamba.state` after clean
shutdown, excluding weights and history. The 32K checkpoint used **40.5%
less disk**. Neither RSS nor footprint fell measurably. Decode order reversed
between the 32K pairs; this initial comparison did not establish a speedup
over FP16.

Both profiles generated the same 64 initial token IDs in each pair. After
restarting before each follow-up, both retrieved the early, middle and late
parcel numbers and produced a valid ATEM call with a fourth number. The
seven installed Muse oracle cases passed the normal criteria (six exact,
one long-prompt near-tie after 111 matching tokens, margin 0.031). This
is lossy compression. `make test_muse_kivi` exercises the last slot with
synthetic attention, not a million-token full-model quality or speed run.

#### Muse Q4_K prefill weight reuse

Muse and Q4_K_M use the same 144-byte Q4_K block layout. Muse's prefill had
loaded the block parser's staged 64-token tiles but did not enable the
Q4_K/Q6_K weight-stationary and whole-matrix predecode pipelines that
Granite and Qwen already used. The staged path therefore decoded the same
Q4_K matrix again for every 64-token product tile.

On 2026-12-30, Q4_K now uses the 128×32 weight-stationary path for Metal 4
batches of at least 64 tokens. For batches of at least 256 tokens, each
matrix is decoded once into a private FP16 scratch buffer and multiplied
directly. The largest Muse matrix needs 253.5 MiB of scratch; the backend's
memory budget includes it. Decode still selects the specialized one-token
GEMV and does not allocate or read this scratch buffer.

Apple M5 Max, 128 GiB, Metal 4, greedy 48-token replies, 2,048-token chunks,
fresh sessions, nominal thermal pressure before and after every run:

| Prompt | Trials | Staged Q4_K prefill | Predecoded Q4_K prefill | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 2 per path | 9.314 s (219.9 tok/s median) | 3.104 s (659.9 tok/s median) | 3.00× |
| 8,192 | 1 per path | 37.533 s (218.3 tok/s) | 13.153 s (622.8 tok/s) | 2.85× |

The paths alternated at 2K and the 8K case was one controlled pair. The
48 generated token IDs matched byte for byte in both comparisons. Decode
was effectively unchanged: 30.60 tok/s versus 30.57 tok/s at 2K and 29.98
versus 30.09 tok/s at 8K. A post-change build measured 612.8 tok/s over the
same 8K prompt. All seven installed Muse oracles retained their previous
result, as did the full-size KIVI and Q4 kernel checks.

This removes repeated Q4 dequantization; it is not a claim that prefill
saturates raw DRAM bandwidth. Weight products remain the largest item, and
KIVI flash attention grows with prompt length. Granite and Qwen already had
the Q4_K_M predecode path, so they did not have this particular gap.

The predecoded FP16 product was then widened from 64×64 to 128×32. It still
traverses K in 32-value tiles and accumulates in FP32, but each weight is read
for 128 prompt rows instead of 64. On the same Apple M5 Max:

| Prompt | Trials | 64×64 | 128×32 | Change |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 2 per tile, paired | 13.010 s (629.7 tok/s median) | 11.064 s (740.4 tok/s) | -15.0%, +17.6% |
| 32,768 | 2 per tile, paired | 63.453 s (516.4 tok/s median) | 56.766 s (577.2 tok/s) | -10.5%, +11.8% |

The 32K measurements were nominal before and after every run. The 48-token
8K continuations had identical SHA-256 hashes across both tiles, the direct
129×65 synthetic product matched bit for bit, and all seven installed Muse
oracles retained their prior result. Q4_K and Q4_K_M select 128×32 by default
on the M5 family; `MOIRAE_QWEN_F16_PREFILL_TILE=64x64` restores the prior tile.

The default Muse chunk was then increased from 2,048 to 4,096 tokens. The
sliding-window append now publishes only the final incoming row for each
wrapped slot, so a chunk may wrap the 2,048-position ring without concurrent
writes to the same position. A 4,096-token synthetic ring test covers two full
wraps. At 8K, paired 4K chunks measured 10.853 s against 11.190 s for 2K
chunks; the output token matched. `MOIRAE_MUSE_PREFILL_CHUNK=2048` preserves
the former boundary, and the long Muse oracle forces that value to retain
explicit cross-chunk coverage.

The 32K 4K-chunk bandwidth run uses three trials with 120 seconds of
cooling and requires thermal pressure 0 before and after every run:

| Trial | 128×32 prefill |
| ---: | ---: |
| 1 | 55.461 s (590.8 tok/s) |
| 2 | 55.499 s (590.4 tok/s) |
| 3 | 55.786 s (587.4 tok/s) |
| Median | **55.499 s (590.4 tok/s)** |

For this report, the fixed 64×64 reference charges 14.155 GB of Q4 source,
50.327 GB of FP16 scratch writes, and 64 reads of that scratch per 4,096-token
chunk. This gives 26.28 TB for 32K. Dividing that fixed workload by the
55.499-second median gives **473.6 GB/s, 77.13% of 614 GB/s**. The wider tile
and chunk deliberately perform less physical traffic, so this is a
reference-equivalent throughput metric, not a hardware DRAM-counter claim.
Raw DRAM saturation is not a useful correctness or speed target for a
compute-bound prefill. The reproduced command is:

```sh
python3 tests/benchmark_muse_kivi_prefill.py \
  --tokens 32768 --chunk 4096 --trials 3 --cooldown 120 \
  --tiles 128x32 --require-75
```

A Granite experiment that merged four query heads sharing one KV head was
correct but rejected. A new 8-token grouped workgroup preserved the existing
32 logical query rows and matched the independent reference, but sequential
MPP/PV chains cost more than the duplicate cache reads they removed. Paired
M5 runs were 16.4-16.7 s against 14.9-16.4 s at 8K and 40.0-40.6 s against
33.5-33.8 s at 16K. Its fallback was restored.

A second Granite form gave each of the four query heads its own SIMD group,
sharing the packed K/V tile and avoiding the sequential MPP/PV chains. It was
also exact, but one-SIMD MPP execution was slower than the original four-SIMD
operation: paired 8K runs measured 16.74-17.07 s against 14.76-15.72 s, with
the same generated token hash. This grouped path was removed as well.

Granite KIVI prefill now reserves 4,096-row activation buffers but keeps
2,048-token chunks for short submissions. At 16,384 new tokens or more it
uses 4,096-token chunks automatically, avoiding the Q4 scratch decode and
read for half as many matrix invocations. At 8K, 4K chunks regressed to
15.007 s from 14.727 s, so the old boundary remains there. At 16K they
improved from 34.886 s to 33.830 s. A 32K run improved from 97.718 s to
89.390 s from nominal pressure (both output hashes matched); another 4K run
reached 83.423 s from pressure level 1. `MOIRAE_GRANITE_PREFILL_CHUNK`
overrides the automatic boundary from 1 to 4,096.

A Qwen KIVI flash experiment grouped four of the six query heads that share a
KV head, then handled the remaining pair in a second workgroup. It matched the
packed-cache reference and the generated token hash, but the 8-token head
groups were slower: paired 8K runs measured 13.56-14.03 s against
12.94-13.20 s for the existing 32-token/one-head path. The dispatch and
two-head tail outweighed shared K/V tile reads, so the kernel was removed.

A 256×32 direct FP16 product was also exact but rejected. At 8K it measured
15.65-15.66 s on Granite against 14.82-14.91 s for 128×32 and was flat to
slower on Qwen (14.57 against 13.18-14.53 s). The 32 KiB output staging left
no practical headroom, so 128×32 remains the wider tile.

A 160×32 direct tile was bit-exact but rejected. Its 20 KiB staging used more
row reuse without filling threadgroup memory, yet paired 8K runs measured
15.169 s against 14.703 s on Granite and 14.184 s against 14.078 s on Qwen.
The generated-token hashes remained identical in all four runs.

A 128×48 direct tile is useful for Qwen but not Granite. It uses 24 KiB of
output staging and lowers the output-tile dispatch count. Qwen measured
13.797-14.181 s at 8K against 13.339-14.435 s, 30.704-31.091 s at 16K
against 32.680-34.793 s, and 82.026 s at 32K against 84.613 s. Granite
improved at 8K but regressed at 16K (32.533 s against 32.197 s). Every
reply hash matched. The M5 KIVI Q4_K_M Qwen profile therefore selects
128×48 by default; Granite and Muse retain 128×32, and
`MOIRAE_QWEN_F16_PREFILL_TILE=128x32` restores the shared prior tile.

A 128×64 tile improves Granite. Its 32 KiB staging remains FP32, so output
elements are stored with the same path as the smaller tiles. Granite measured
14.267-14.656 s at 8K against 14.863-14.940 s, 31.235 s at 16K against
32.197-32.977 s, and 78.666 s at 32K against 88.913 s. All generated-token
hashes matched. The M5 Granite KIVI profile selects 128×64 by default,
independent of Qwen's 128×48 path.

Qwen KIVI prefill also benefits from larger chunks after the 128×48 GEMM
change. With 4K chunks, 8K measured 12.704-12.710 s against
12.995-13.637 s for 2K, and 16K measured 30.840-31.182 s against
31.368-31.682 s. Extending to 8K measured 12.412-12.423 s at 8K, 30.489 s
at 16K, and 79.918 s at 32K against 81.200 s with 4K. A 16K chunk measured
79.632 s at 32K, essentially equal to 8K. Qwen KIVI now uses 8,192-token
chunks for submissions of that size or larger, keeps 2,048 below the
threshold, and accepts `MOIRAE_QWEN_PREFILL_CHUNK=1..8192`.

A 128×128 tile was bit-exact only by exporting the FP32 cooperative result
element by element into a 32 KiB FP16 staging tile. That path took 62.154 s
on Granite and 57.763 s on Qwen at 8K, against roughly 14 s, so it was
removed. A half-precision accumulator compiled but changed 52.5% of the
synthetic outputs and was rejected before end-to-end timing.

A second 128×128 prototype stored FP32 directly in a private device scratch
buffer and converted to FP16 afterward, preserving bit parity without
threadgroup export. At 8K the extra global write/read and high-register tile
took 21.270 s on Granite and 15.629 s on Qwen, so it was removed as well.

A Metal 4 tensor version of Qwen KIVI flash staged the same packed K/V into
threadgroup memory and ran the QK/PV products with MPP. It was exact and
sometimes faster at 16K, but the reversed pair was slower: 31.666 s for MPP
against 31.193 s for the SIMD kernel; at 8K it was 13.549 s against
13.121 s. The tensor path was removed.

Granite KIVI MPP attention was also tested with 64 rather than 32 key
positions per tile. Halving the tile/barrier count preserved exact output but
did not improve the pipeline: 8K measured 14.811-15.623 s and 16K 32.407 s,
inside or above the existing 32-key ranges. The 30 KiB shared-memory variant
was removed.

Qwen's six query heads sharing one KV head were placed on six independent
SIMD groups in a 192-thread workgroup, with eight prompt tokens and one
packed K/V tile. The kernel was exact but slower: 32.700-31.967 s at 16K in
the two orders against 31.132-30.806 s for the original path. Serial query
staging and final output staging outweighed the lower K/V tile traffic, so
the grouped-six kernel was removed.

A fused-half variant shared QK and packed-K/V staging across the two
128-coordinate output halves. It worked for full 32-token blocks and looked
faster in isolated 16K runs, but the independent packed-cache reference
found NaNs on token 24/head 0 for 33- and 70-token partial tails. It was
removed; full-block reply hashes were not sufficient parity evidence.

At exactly 32K Qwen KIVI decode, the 256-range cap rounded to 129 actual
ranges and measured 74.79% in a three-run harness. A cap of 128 rounded to
65 ranges and fell to 74.37%; 40 rounded to 33 and fell to 73.35%. A cap of
64 rounds to 43 768-position ranges and preserved the baseline reply hash.
Combining that dispatch with the word-load Q6_K path for unaligned 210-byte
blocks produced a five-run median of 460.65 GB/s, 75.024%, at 27.42 tok/s;
the range was 74.09-75.15%. Qwen KIVI uses this pair by default and
`MOIRAE_QWEN_KIVI_SPLIT_RANGES=1..256` remains diagnostic.

The 640-position direct-chunk override was exact but rejected at 73.76%;
hoisting invariant query vectors outside the tile loop was exact but
regressed the five-run median to 74.43% from extra register lifetime.

A 256-thread Qwen prefill kernel shared packed K and query staging across
both 128-coordinate halves while retaining independent scores and online
softmax state. It matched the quantized partial-tail reference, but the
32K pipeline measured 78.170 s against 78.479 s (0.4%) and ended above
nominal thermal pressure, so the kernel was removed.

Granite KIVI prefill attention now accumulates in registers. Committing
every dispatch separately at 32K showed where a fresh Granite prompt goes:
39.7 s of GPU time in weight products (54.7%) and 30.2 s in attention
(41.6%), against 81.4% and 12.5% at 8K. The attention kernel ran at about
18.6 TFLOP/s while the products reached 47. Pointing every K/V read at one
32-position tile made the kernel only 8% faster, so it was not waiting on
memory. Taking its stages out one at a time on the last 4,096-token chunk
of a 32K prompt (114 ms a dispatch) put 29% in the step that read each PV
product back from threadgroup memory and rescaled it, 29% in the QK
product, 22% in PV and 21% in the softmax.

`granite_kivi_causal_gqa_batched` keeps the 32-key tiles, the softmax
groups and the arithmetic of `qwen_causal_gqa_batched_metal4`, and changes
how the work is laid out:

| Step, standalone on that chunk | Time a dispatch |
| --- | ---: |
| 32 queries, product stored and read back (previous kernel) | 111.6 ms |
| Each thread accumulates the PV elements it owns in the cooperative tensor | 72.6 ms |
| No barrier at the end of a tile | 70.7 ms |
| Static shapes and no mask for tiles that precede every query | 62.9 ms |
| Tile maxima and sums leave the softmax loop in registers | 60.9 ms |
| Running softmax state in registers for those tiles | 58.7 ms |
| Eight SIMD groups and 64 queries to a threadgroup | 52.1 ms |

Every row produced the same bytes as the previous kernel. Two, four and
sixteen SIMD groups (16, 32 and 128 queries) took 82.0, 59.0 and 64.2 ms;
six and ten groups place the elements differently and are not used. Reading
one element at a time with a scale factor loaded for each was slower than
the previous kernel (157 ms): a thread owns its 32 elements in runs of four
that share a query, and the kernel loads the two factors once a run. That
layout is the implementation's, so `granite_kivi_gqa_layout` reports it
when the pipelines are built and the bridge keeps the previous kernel
wherever the runs, the static and edge products, or the coverage of a
64-query tile differ. `MOIRAE_GRANITE_ATTENTION_QUERY_TILE=32` selects the
previous kernel.

Three paired 32K prefills, 75 seconds of cooling, nominal pressure before
every run:

| Trial | Previous kernel | Register accumulation |
| ---: | ---: | ---: |
| 1 | 78.740 s | 64.239 s |
| 2 | 78.552 s | 63.800 s |
| 3 | 80.511 s | 62.854 s |
| Median | 78.740 s (61.49%) | **63.800 s (465.98 GB/s, 75.89%)** |

The previous kernel ended all three runs at pressure level 1 and the new
one at nominal. The three results span 75.37-77.03%, so the pass is narrow.
Committed separately again, attention fell to 15.8 s. The completed-turn
cache of an 8K and of a 32K greedy prefill has the same SHA-256 with either
kernel, `test_granite_kivi` compares the two bit for bit on five shapes
(aligned and unaligned starts, full and partial query tiles), and the five
Granite oracles and three checkpoint tests pass.

The predecoded FP16 product no longer holds its SIMD groups in step on
every K tile. The four direct kernels had a threadgroup barrier after each
32-value step of K, inherited from the staged kernel. Nothing in that loop
is shared: the operands are read-only and the partial sums are the
cooperative tensor's, private to each thread. The barrier after the result
is stored to threadgroup memory remains. The kernels are now one template,
`gemm_f16_direct`, with a free-running instance and one that keeps the
barrier, and whole tiles take static shapes. Standalone, five dispatches
each, with identical output bytes in every pair:

| Product (tokens × outputs × K), tile | Barrier | Free-running |
| --- | ---: | ---: |
| Granite gate/up, 4,096 × 32,768 × 4,096, 128×64 | 22.11 ms | 18.88 ms |
| Granite down, 4,096 × 4,096 × 32,768, 128×64 | 24.33 ms | 29.44 ms (20.4-33.4) |
| Qwen gate/up, 8,192 × 17,408 × 5,120, 128×48 | 27.25 ms | 24.09 ms |
| Qwen down, 8,192 × 5,120 × 17,408, 128×48 | 28.91 ms | 25.98 ms |
| Muse gate/up, 4,096 × 19,968 × 6,656, 128×32 | 19.39 ms | 19.24 ms |
| Muse down, 4,096 × 6,656 × 19,968, 128×32 | 24.22 ms | 22.84 ms |

With 4,096 tokens and outputs, free-running gained 10-15% at K of 8,192,
16,384 and 24,576 and lost 3-7%, unevenly, at 32,768, so the bridge keeps
the barrier above 24,576, which is Granite's MLP down projection only.
`MOIRAE_QWEN_F16_PREFILL_FREE_K` moves that boundary and 0 restores the
barrier everywhere. Two variants were measured and left out. Skipping the
barrier at run time inside one loop gave the free-running product none of
the gain (20.6 ms on Granite gate/up), which is why there are two
instances. Putting the output tiles along the grid's x was 3% faster still
for Granite's 4,096-token chunks but 24-45% slower for Qwen's 8,192.

Cooled pairs with `MOIRAE_QWEN_F16_PREFILL_FREE_K=0` as the reference:

| Engine, prompt | Pairs | Barrier | Free-running | Change |
| --- | ---: | ---: | ---: | ---: |
| Granite, 32,768 | 3 | 63.477 s (76.28%) | **60.493 s (80.04%)** | -4.7% |
| Muse, 32,768 | 2 | 54.503 s (78.54%) | 53.840 s (79.51%) | -1.2% |
| Qwen, 8,192 | 3 | 12.204 s | 11.442 s | -6.2% |
| Muse, 8,192 | 3 | 10.640 s | 10.486 s | -1.4% |

Granite's 8K prefill fell from 13.87 s to 12.21 s in a single pair, so the
gain at 32K is smaller than the products' own: four of the six 32K Granite
runs ended at thermal pressure level 1. Six repeated dispatches of three of
the products gave one SHA-256 each with and without the barrier, the
completed-turn cache of an 8K prefill is byte-identical in both modes on
all three engines, and the tile test now requires equal bytes from all
four tiles in both modes and checks them against a double-precision
product.

Qwen KIVI prefill attention now runs on the Metal 4 tensor products.
Committed one dispatch at a time, a 32K Qwen prompt spent 36.3 s of its
78.4 s of GPU time (46%) in `q35_kivi_flash`, 33.6 s (43%) in weight
products and 5.1 s (7%) in the DeltaNet scan. That kernel gave 32 queries
of a head and half of its 256 output coordinates to four SIMD groups, so it
formed QK twice a head on the SIMD-group matrices, and every threadgroup
dequantized the packed K/V of every tile it read.

`q35_attention_flash_tensor` gives 32 queries of a head and all 256
coordinates to eight SIMD groups. QK is one product over 64 keys. The
online softmax and PV keep the 16-key steps and the FP16 weights relative
to the running maximum. The accumulator is the PV product's cooperative
tensor, as in Granite's kernel: a thread rescales the elements it owns when
a query's maximum grows, and tiles that precede every query of a full block
take static shapes and no mask. The kernel reads dense FP16 K/V, so
`q35_kivi_expand` expands a layer's packed history once a layer and chunk
and `q35_attn_prep` writes the chunk's rows after it.

Standalone on the last 2,048 queries of a 32K prompt with dense FP16 K/V,
`q35_attention_flash_256` (the same SIMD-group kernel without the
dequantization) took 257 ms a dispatch and the tensor kernel 54.7 ms. The
first tensor version took 67 ms. Larger softmax tiles were faster and less
accurate: 32 keys took 53 ms with 0.74% more RMS error against a
double-precision reference and 64 keys 51 ms with 1.27% more, so the steps
stayed at 16. FP32 probabilities cost 7% more error with a relaxed PV
product and 72 ms with a strict one. 128-key QK tiles took 95 ms, four SIMD
groups 80 ms and sixteen about the same as eight.

The results are not those of `q35_kivi_flash` bit for bit, unlike the
Granite attention and the product changes above.
`simdgroup_multiply_accumulate` adds one term at a time and the tensor
products add in blocks of 16; tensor products of one term at a time
reproduce the old sums and are far too slow. The kernel was accepted on
equal error instead:

| Case | Outputs that differ | Largest difference | RMS error, SIMD | RMS error, tensor | Largest error, both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seven shapes of 1-129 queries starting at 0-4,096 | 1.82% | 4.88e-04 | 3.0683e-05 | 3.0682e-05 | 9.752e-04 |
| 2,048 queries at 30,720-32,767 | 8.82% | 1.53e-05 | 1.4682e-06 | 1.4675e-06 | 1.537e-05 |

Errors are against a double-precision reference on the same FP16 inputs;
the 32K errors come from three 64-query slices. Where the two kernels
differ at 32K, 89% of the values are adjacent halves.

Three cooled 32K pairs with `MOIRAE_QWEN_KIVI_FLASH=simd` as the reference,
nominal pressure before every run:

| Trial | `q35_kivi_flash` | Tensor products |
| ---: | ---: | ---: |
| 1 | 76.497 s | 47.134 s |
| 2 | 75.797 s | 47.137 s |
| 3 | 76.481 s | 47.752 s |
| Median | 76.481 s (53.58%) | **47.137 s (533.8 GB/s, 86.94%)** |

The SIMD kernel ended two of its runs at pressure level 1 and the tensor
kernel all three at nominal. Nine cooled 32K runs of the tensor kernel span
47.13-48.56 s (84.40-86.95%); an earlier set of three pairs, with the dense
copy as two Metal allocations, measured 48.267 s (84.91%) against 76.610 s.
Two 8K pairs measured 9.755 s against 11.393 s. A 255-token prompt after a
restored 32K history prefilled in 1.17 s against 1.74 s. Decode is
unchanged: three cooled runs at 32,768 tokens gave 27.50 tok/s, 75.24%
(75.09-75.24%). The first token after every prefill was the same with both
kernels, and the 96 sampled tokens of the decode benchmark were the same
whether the SIMD or the tensor kernel had built the 32K cache. Committed
one dispatch at a time again, attention fell from 36.3 s to 8.1 s of GPU
time and the prompt from 78.4 s to 47.0 s, of which weight products are
30.2 s (64%) and the DeltaNet scan 5.3 s (11%).

The dense copy takes 2 KiB a position for each of K and V: 2 GiB at 512K.
Metal wires a buffer whole, and so makes every page of it physical, when a
dispatch first takes it, whatever the dispatch reads or writes. A 4 GiB
buffer of which a kernel wrote 64 MiB took 4.1 GiB of free memory and
62-65 ms of kernel time on first use as a Metal allocation, as an anonymous
private mapping and as a sparse file mapped shared, the last two bound
without a copy. Later uses cost nothing until the GPU had been idle (about
1.2 s is enough), after which wiring cost 21-23 ms again. GPU reads ran at the
same speed from all three, and only the Metal allocation appeared in the
process footprint (4,214 MiB against 118 MiB). Binding the first 128 MiB of
a 2 GiB mapping made 128 MiB physical.

The copy is therefore a sparse file in the backends' scratch directory
(`MOIRAE_TMP`), mapped shared and unlinked at once, and it is bound to
Metal 32,768 positions (64 MiB a plane) at a time as prompts reach them.
The anonymous mapping showed no advantage over the file in time or memory.
System-wide free memory fell by 19.50 GiB during an 8K prefill with the
SIMD kernel, by 21.41 GiB with the copy as two 1 GiB Metal allocations and
by 19.63 GiB with the file-backed binding; a 32K prefill took 19.69 GiB.
Most of that is not the prompt's: the backend's 16.5 GiB cache reservation
is bound whole, so it is physical from the first dispatch that takes it,
which spends about 0.28 s wiring it. The budget check counts the copy's
2 GiB, and a machine without room for it keeps `q35_kivi_flash`, as does a
library without the Metal 4 kernels or a cooperative tensor laid out other
than the kernel assumes (`q35_attention_flash_tensor_layout` reports it at
startup).

Every wired page counts as modified, so a file-backed buffer can reach the
disk whole: `msync` after the GPU had been idle wrote 2,048 MiB for 64 MiB
of data, and `msync` while the pages were wired wrote nothing. Left alone,
nothing was written in ten idle minutes, nor after the process exited when
the file had been unlinked. A build that bound 4,096 positions at a time,
and so bound again on nearly every pass, saved byte-identical caches for an
8K prompt in 2K chunks and for a 36,864-token prompt, and the file-backed
copy saved the same 4K cache as the Metal allocations. `test_qwen3_5_kernels`
compares the tensor kernel with the reference and with the SIMD kernel on
five shapes, requires its RMS error to stay within 1% of the SIMD kernel's
and runs an expanded packed history through it; the three Qwen KIVI
checkpoint tests pass.

The live caches of the Qwen and Muse KIVI profiles are files of the same
kind now. Beside a checkpoint they were anonymous private mappings of 16.5
and 6.8 GiB; `map_unnamed_kv_cache` maps a sparse file in the scratch
directory instead and unlinks it at once. Nothing measurable changed. The
completed-turn caches of a 4K Qwen prompt and of 300- and 4,096-token Muse
prompts have the same SHA-256 as with the anonymous mappings. Free memory
fell by 19.78 GiB against 19.80 GiB during an 8K Qwen prefill and by
8.18 GiB against 8.08 GiB on Muse. Cooled decode at 32,768 tokens,
alternating the two builds:

| Engine | Pairs | Anonymous mapping | Unnamed file |
| --- | ---: | ---: | ---: |
| Qwen3.8 27B | 9 | 27.50 tok/s (75.24%) | 27.52 tok/s (75.30%) |
| Muse Glimmer 1.5 30B | 3 | 30.71 tok/s (76.15%) | 30.74 tok/s (76.22%) |

The two differed by at most 0.5% within a pair, in either direction, and
every reply hash matched. A backend killed in the middle of a prefill
leaves its scratch directory empty, where the named temporary cache of a
backend without a checkpoint stays. Such caches found in `/tmp` some hours
after their backends had been killed were on disk whole, 16.0 or 16.5 GiB
each; a file watched for 15 minutes after its process exited still held
nothing. The scratch volume needs the cache's size and 1 GiB free when a
KIVI backend starts, which the anonymous mapping did not.

Muse's three-run 32K check (`tests/benchmark_muse_kivi_prefill.py` with 120
seconds of cooling and `--require-75`), repeated at these commits, measured
51.395, 51.567 and 51.350 s: a 51.395-second median, 511.4 GB/s by the
64×64 reference traffic, **83.29%**, against 55.499 s (77.13%) before the
free-running products. The three reply hashes matched.

The same 8K run shape, with every dispatch committed separately for kernel
timing, gives the following useful composition. These percentages describe
GPU time in the profiling build, not physical DRAM transactions:

| KIVI engine | Total GPU time | Matrix products | Q4 dequantization | Attention / scan | Cache pack / copy / expand |
| --- | ---: | ---: | ---: | ---: | ---: |
| Granite 4.2 30B | 15.99 s | 81.4% | 4.0% | 12.5% | 0.4% |
| Muse Glimmer 1.5 30B | 12.79 s | 80.7% | 4.3% | 13.1% | <0.1% |
| Qwen3.8 27B | 14.03 s | 66.6% | 3.7% | 16.4% KIVI flash + 9.4% DeltaNet scan | <0.1% |

This table predates the Granite and Qwen attention kernels and the
free-running products above. At 32K the weight products are now the largest
cost on both engines (30.2 s of 47.0 s on Qwen), followed by attention and,
on Qwen, the DeltaNet scan. Granite's incremental prefill deserves a
separate benchmark: like Qwen now, and unlike Muse, it expands one layer's
packed prior K/V into a dense per-layer staging buffer. That path is
invisible in a fresh prompt with no prior history.

#### Muse KIVI single-token decode

Apple M5 Max, Metal 4, 2026-12-29. These are median **backend decode**
rates before and after tuning the same KIVI profile, not a comparison with
FP16. They exclude startup, checkpoint restore and prefill.

| Tokens before decode | Pairs | Original KIVI (tok/s) | Tuned KIVI (tok/s) | Change |
| ---: | ---: | ---: | ---: | ---: |
| 8,347 | 4 | 29.561 | 30.691 | +3.82% |
| 32,793 | 8 | 27.618 | 28.682 | +3.85% |

The original backend saved a session after reading 430 or 1,788 station
records. Each run resumed a fresh APFS clone at 8,310 or 32,756 tokens,
prefilled only a 37-token request for a report, then generated 96 greedy
tokens. The tuned build was faster in all 12 pairs. Token histories matched
byte for byte across all runs at each length.

The order reversed each pair, with 45 seconds of cooling after priming and
eight seconds between runs. Thermal pressure was 0 before and after every
timed run except the first 32K baseline (1/1). The table includes that run
and a second four-pair 32K block from the same checkpoint without another
long prefill. That block alone measured +3.92%. These are short bursts,
not sustained rates.

The Q4_K matrix-vector kernel now unpacks scales, minima and codes with
word operations. Across all 417 real projections and seven input vectors,
all 23,964,864 FP16 outputs matched the original bit for bit on each of
the Metal 4 and legacy paths. Local attention uses eight query heads per
workgroup instead of 16. Packed global attention keeps 16 but can use 256
ranges for a single token. At 32,769 positions this gives 129 ranges rather
than 65 after rounding to 256-position tiles. Multi-token splits still use
at most 128 ranges, so the existing partials buffer and K/V reservation
are unchanged.

In a separate prototype with 330,220 synthetic history positions, the 13
global attention layers alone took 32.133 ms before the range change and
29.572 ms after. This was not a full-model decode measurement at 330K.

#### Cooled 32K KIVI bandwidth target

The later [three-engine comparison](../KIVI-8BIT.md#cooled-32k-bandwidth-benchmark)
uses exactly 32,768 tokens before decode, 96 normal-sampling tokens with
seed 21, private checkpoint clones and at least 60 seconds of cooling.
It counts active tensor payload and live cache/state reads in decimal GB/s,
not the backends' historical file-size/GiB estimates. Its 75% target is
460.5 GB/s; this is not a sustained-throughput or hardware-counter claim.

The three-run medians were Granite 81.67% (501.45 GB/s), Muse 76.17%
(467.69 GB/s) and Qwen 75.00% (460.52 GB/s). Qwen's 74.98-75.07% range
crossed the threshold, so its nominal pass is borderline rather than a
robust performance floor. All measured 96-token output hashes matched
the corresponding preserved baseline.

Muse now uses a matrix-unit global decode path from 8K positions, with
FP32 softmax and accumulation and high/low half probability components.
The existing scalar path remains for short contexts and multi-token work.
Qwen KIVI caches temporal-group K scales, vectorizes and unrolls packed V
reconstruction, and enables the already-tested word-wise Q4_K weight path.
Neither change alters the cache or checkpoint format.

#### Prefill ceiling: multiply-adds, not the memory bus

The prefill percentages above divide a fixed reference workload by the
measured time: the bytes the 64×64 predecoded path would move for the same
prompt. They are not the share of the memory bus in use, and 100% is not a
limit. The 128-row tiles read each weight half as often, so for the 32K
Muse check the benchmark models 13.40 TB of actual traffic against 26.28 TB
of reference: 260.7 GB/s, 42.5% of 614 GB/s, while the metric reads 83.29%.

What limits a batch is arithmetic. Every weight of a projection takes part
in one multiply-add per token, so a prompt costs two FLOP per weight and
token whatever the tile. On the predecoded FP16 path the products above,
as the bridge dispatches them, run at 45 to 61 TFLOP/s standalone, by
shape: Granite 58.2 for gate/up and 45.2 for down, Qwen 60.6 and 56.2, Muse
56.6 and 47.7. Over a whole 32K Qwen prompt they averaged 52.8 TFLOP/s
(1.594 PFLOP in 30.2 s of GPU time), and Granite's 47.0 before the K-tile
barrier went. For a 32K prompt:

| Engine | Dense products | Products alone at 50 TFLOP/s | At 60 TFLOP/s | Measured, everything |
| --- | ---: | ---: | ---: | ---: |
| Granite 4.2 30B | 1.865 PFLOP | 37.3 s, 879 tok/s (130%) | 31.1 s, 1,054 tok/s (156%) | 60.493 s, 542 tok/s (80.04%) |
| Muse Glimmer 1.5 30B | 1.649 PFLOP | 33.0 s, 993 tok/s (130%) | 27.5 s, 1,192 tok/s (156%) | 51.395 s, 638 tok/s (83.29%) |
| Qwen3.8 27B | 1.594 PFLOP | 31.9 s, 1,028 tok/s (129%) | 26.6 s, 1,233 tok/s (154%) | 47.137 s, 695 tok/s (86.94%) |

The percentages are the same reference metric. The two middle columns are
ceilings, not forecasts: they give attention, the DeltaNet scan,
dequantization and every small kernel no time at all, and on the measured
Qwen prompt those take 16.8 of 47.0 s of GPU time.

Meta's chart for Muse Glimmer 1.5 on an M5 Max shows 1.4K, 1.5K, 1.4K,
1.3K, 1.2K and 812 tok/s of prefill at 128, 512, 2K, 8K, 32K and 128K input
tokens, at batch size 1
([announcement](https://research.meta.ai/blog/muse-glimmer-1-5)); it does
not name the checkpoint or the machine's memory. At 32K that is 27.3 s:
157% on the reference metric, and 60.4 TFLOP/s on the dense products alone
if nothing else took time. The FP16 path would need its best standalone
rate on every product and everything else at no cost. Meta's Metal
checkpoint does not take that path:

- **INT8 activations on INT4 weights.** Its INT4 scheme quantizes the input
  of every linear layer to INT8 per token and multiplies it by INT4 weights
  of group size 256, on what the
  [model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B#optimized-for-local-deployments)
  calls the native INT8 operations of the M5's Neural Accelerators. The
  model was trained for this by quantization-aware distillation, and Meta
  reports a 2.0% average accuracy loss against full precision over 16
  benchmarks. Moirae serves the same trained INT4 weights, as Q4_K, with
  FP16 activations, which the card lists for runtimes without INT8
  activation acceleration. Four-bit weights are also a quarter of the bytes
  of the FP16 expansion that Moirae multiplies.
- **Fused projections.** Q, K, V and the output gate are one product, and
  the MLP's gate and up another
  ([model.py](https://github.com/pytorch/executorch/blob/1ed82c696d58d829bb9761f6a80b3b8a7b063504/examples/models/muse-glimmer/model/model.py)).
  The arithmetic is the same; Moirae dispatches them separately.
- **A BF16 K/V cache outside the graph**
  ([provenance](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch/blob/main/metal-int4-text/provenance/provenance.json)),
  so attention dequantizes nothing, at twice the cache memory of KIVI-8.

The two engines therefore sit at different points of one trade between
speed, numerical precision and memory. Up to the FP16 ceiling, speed is
engineering and costs no precision: fused projections and cheaper attention
are of that kind. Past it the products themselves must get cheaper, which
means narrower operands, and Meta pays for those in training and in the
2.0% above. The same trade appeared in small in Qwen's tensor attention,
where 32- and 64-key softmax tiles were 4% and 7% faster with 0.74% and
1.27% more error and were not adopted. Meta's engine has not been run on
this machine, but its arithmetic has: the
[W4A8 profile](#muse-glimmer-15-w4a8-int8-activations-on-the-int4-weights)
below multiplies INT8 activations by the INT4 weights inside the Muse
backend, and measures both what that buys and what it costs.

### Muse Glimmer 1.5 W4A8: INT8 activations on the INT4 weights

Apple M5 Max, Metal 4, 2027-01-01. `make muse_w4a8_q4_k` builds the ordinary
Muse backend and FP16 K/V cache with the arithmetic of Meta's Metal engine
in its linear layers ([what it computes](README.md#muse-w4a8)), to compare
that arithmetic with FP16 activations on the same weights, the same machine
and the same engine. It has no DFlash-2. The profiles below are builds of
one tree and read the same Q4_K file.

#### Prefill and decode

`tests/benchmark_muse_w4a8.py` takes a fresh session through the real
frontends and backend for every run. Profiles alternate; each row is the
median of three runs, every one at nominal thermal pressure before and after
and with no other engine on the GPU. Cooling between runs was 120 s at 32K,
60 s at 8K and 45 s at 512 tokens. The builds were greedy, and the replies
of a profile were identical across its runs. The percentage is the
reference metric of the KIVI prefill checks, which is a speed on a common
scale and not the traffic of a W4A8 run. Both profiles used the SIMD-group
prompt attention, the only one at the time; the
[tensor attention](#muse-glimmer-15-prompt-attention-on-the-metal-4-tensor-products)
below shortens the prompts of both.

| Prompt | Profile | Prefill | Rate | Reference metric | Decode after it |
| ---: | --- | ---: | ---: | ---: | ---: |
| 512 | FP16 activations | 1.018 s | 503 tok/s | 74.7% | 32.16 tok/s over 256 |
| 512 | W4A8 | 0.666 s | 769 tok/s | 114.2% | 31.89 tok/s |
| 8,192 | FP16 activations | 10.066 s | 814 tok/s | 106.3% | 29.00 tok/s over 128 |
| 8,192 | KIVI-8 G128 | 9.879 s | 829 tok/s | 108.3% | 30.65 tok/s |
| 8,192 | W4A8 | 6.668 s | **1,229 tok/s** | 160.5% | 30.32 tok/s |
| 32,768 | FP16 activations | 52.101 s | 629 tok/s | 82.2% | 27.47 tok/s over 64 |
| 32,768 | W4A8 | 36.032 s | **909 tok/s** | 118.8% | 27.81 tok/s |

W4A8 prefills 1.53, 1.51 and 1.45 times as fast as FP16 activations at the
three lengths. Decode does not pay for it: a token takes 209 more small
dispatches to quantize the inputs of its linear layers, and the W4A8
matrix-vector kernel, which has one scale and one minimum to decode per
block, makes up for them.

A backend starts for every run above, so the 512-token rows include what
only a first prompt pays. Short prompts are better measured on a backend
that has already answered. With `--followups 128,512,2048` one backend
takes a 300-token prompt and then each follow-up size twice; these are
medians of six turns from three sessions of each profile, 45 s apart:

| Follow-up turn | FP16 activations | W4A8 |
| ---: | ---: | ---: |
| 128 tokens | 0.441 s, 291 tok/s | 0.168 s, 762 tok/s |
| 512 tokens | 0.689 s, 743 tok/s | 0.430 s, **1,191 tok/s** |
| 2,048 tokens | 2.499 s, 820 tok/s | 1.668 s, **1,228 tok/s** |

Below 256 tokens the FP16 path multiplies without expanding the weights,
which costs more per token. W4A8 takes every prompt through the same
product, and repacks every matrix whatever the prompt's length: about 50 ms
of the 128-token turn's 168.

Meta's chart shows 1.4K, 1.5K, 1.4K, 1.3K and 1.2K tok/s at 128, 512, 2K,
8K and 32K tokens. W4A8 here reaches 0.76K, 1.19K and 1.23K on the warm
follow-ups and 1.23K and 0.91K on the 8K and 32K prompts. The 32K gap is
not in the products alone. The linear layers took 16 s less than with FP16
activations; by the kernel rates below they are about 19 s of the 36 s that
remain. The other 17 s are what W4A8 leaves alone, above all FP16 attention
over 32K positions in the 13 global layers, whose cost grows with the square
of the prompt: four times the 8K prompt's time is 26.7 s. The tensor prompt
attention below is the answer to that part.

#### Kernels

The same matrices as standalone kernels, 4,096 tokens, each kernel run back
to back after a warm-up (medians of three runs of five dispatches):

| Matrix, outputs × inputs | FP16 expand | FP16 product | W4A8 quantize | W4A8 repack | W4A8 product | INT8 × INT4 alone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP gate, up: 19,968 × 6,656 | 0.99 ms | 18.60 ms, 58.5 TFLOP/s | 0.16 ms | 0.29 ms | 11.80 ms, 92.3 TFLOP/s | 10.51 ms, 103.6 TFLOP/s |
| MLP down: 6,656 × 19,968 | 0.75 ms | 21.88 ms, 49.8 TFLOP/s | 0.50 ms | 0.30 ms | 12.39 ms, 87.9 TFLOP/s | 10.85 ms, 100.3 TFLOP/s |
| Q, gate: 4,096 × 6,656 | 0.12 ms | 3.84 ms, 58.1 TFLOP/s | 0.17 ms | 0.04 ms | 2.40 ms, 93.0 TFLOP/s | |
| Output: 6,656 × 4,096 | 0.23 ms | 3.80 ms, 58.7 TFLOP/s | 0.09 ms | 0.04 ms | 2.33 ms, 96.0 TFLOP/s | |

The Metal 4 tensor product on INT8 and packed INT4 operands runs at 100 to
104 TFLOP/s here, 1.8 to 2.0 times the FP16 product. Folding every
256-weight block into FP32 with its scale and offset, which the weights'
per-block scales require, adds 12 to 14% to its time, and the complete
product is 1.58 to 1.77 times as fast as the FP16 one. Quantizing a layer's
input is shared by the projections that read it. The scratch a prompt needs
falls from 253.5 to 146 MiB.

Shapes of the product that were measured and not kept, on the gate/up
matrix: tiles from 64×64 to 256×128 tokens by outputs on 4 to 32 SIMD
groups, all within 2% of the 128×32 default; a product to each SIMD group
(32×32 equal, 16×64 and 32×64 slower); folding the difference of running
sums instead of resetting them (13% slower); keeping two or four blocks in
separate sums before folding (slower, 12% and 52%); and reading the Q4_K
blocks in place as UINT8 × UINT4 with biased codes (12.36 ms against 10.47
ms alone). An INT32 destination is the only one the product accepts for
integer operands without scale planes, and its scale planes are powers of
two over 32 weights, so the per-block FP16 scales cannot ride in the product.

Standalone kernels must run back to back to be timed. With 0.7 s of idle
between runs the GPU has slowed down by the time each starts: the gate/up
FP16 product then measures 21.9 ms instead of 18.6, and the 3.8 ms products
7.0 ms.

#### Fidelity

W4A8 is not a faster way to the same numbers. The model was trained to have
its activations rounded, and Moirae's other profiles do not round them, so
the two disagree by design. `tests/compare_muse_logits.py` takes one token
history through each build's prompt path and compares the next-token logits
with those of FP16 activations; KIVI-8, the repository's other lossy
profile, is the yardstick. On the first 16,384 tokens of this repository's
README as of `1b41779`, at every sixteenth position:

| Against FP16 activations, 1,024 positions | W4A8 | KIVI-8 G128 |
| --- | ---: | ---: |
| Same first choice | 95.3% | 99.8% |
| Reference margin where the choice differs, median and largest | 0.17 and 1.20 logits | 0.008 and 0.016 |
| Divergence of the distribution, mean | 0.0146 nats | 0.00004 nats |
| Difference of the reference's ten largest logits, RMS | 0.72 | 0.06 |
| Log-likelihood of the text per token (FP16: -1.4616) | -1.4703 | -1.4612 |

The first 16,384 tokens of this file at the same commit give 94.8% and
99.9% for the first choice, 0.018 and 0.00004 nats, and 0.51 and 0.03 for
the logits. INT8 activations move the logits twelve to sixteen times as far
as the 8-bit cache does, and change one choice in twenty, at close calls.
The likelihood of the text falls by 0.009 and 0.017 nats per token on the
two texts, with standard errors of 0.006 and 0.008: small, and in the
direction of the 2.0% average accuracy loss Meta reports for the scheme
over 16 benchmarks. Against the Hugging Face captures, which used FP16
activations, the greedy oracle finds three of seven cases exact and four
that part at a near-tie after 23 to 39 tokens (oracle margins of 0.08 to
0.23 logits); FP16 activations give six exact and one near-tie after 111
tokens (0.03). Those are the results with the SIMD-group prompt attention;
[with the tensor kernel](#logits-and-replies) one W4A8 case parts at 0.33,
which is as likely for this profile as not.

The second cost is that the output depends on the path. The same 768 tokens
taken one at a time, as decoding does, and as one prompt:

| One token at a time against one prompt, 192 positions | FP16 activations | KIVI-8 G128 | W4A8 |
| --- | ---: | ---: | ---: |
| Same first choice | 99.0% | 100% | 92.7% |
| Divergence of the distribution, mean | 0.00002 nats | 0.00002 nats | 0.024 nats |
| Difference of the ten largest logits, RMS | 0.016 | 0.022 | 0.72 |

The single-token and prompt kernels of attention and normalization differ
in the last place of an FP16 value. Rounding to INT8 turns a share of those
differences into whole code steps, layer after layer, and the two paths end
with different rounding noise: as far from each other as either is from FP16
activations. It is not the W4A8 matrix-vector kernel, which agrees with the
prompt's product in 99.9% of outputs and to the last place in the rest:
taking single tokens through the prompt's own product left the difference at
0.64. A W4A8 history that is replayed as a prompt can therefore continue
differently from the session that decoded it, and `make MUSE_W4A8=1
test_muse_checkpoint` accepts that after a full replay where the other
profiles must reproduce the reply. The prompt path itself is deterministic:
a 2,048-token prompt taken whole and in chunks of 512 and 128 tokens gave
the same logits bit for bit, in W4A8 and with FP16 activations.

### Muse Glimmer 1.5 prompt attention on the Metal 4 tensor products

Apple M5 Max, Metal 4, 2027-01-01. With the W4A8 products in place, most of
what a 32K prompt had left was attention: every 4,096-token chunk attends to
all earlier positions in the 13 global layers, and `muse_attention_flash`
did that by copying keys and values into threadgroup memory 16 at a time
and multiplying 8×8 SIMD-group matrices. `muse_attention_flash_tensor` takes
its place where the cache is FP16, which is every layer of the ordinary and
W4A8 profiles. A threadgroup of four SIMD groups takes 32 queries of a head.
S = Q Kᵀ is one tensor product over 64 keys, read in place; the online
softmax keeps the 16-key steps and base-2 FP16 weights of the earlier
kernel; and P V accumulates into the product's cooperative tensor, which a
thread rescales where a query's maximum grew. Prompts of eight tokens or
fewer and decoding take the split kernels, which are unchanged.

The numbers are not the same. A tensor product adds its terms in another
order than the SIMD-group matrices, so outputs differ in the last place,
and the change was adopted on that understanding. `MOIRAE_MUSE_FLASH=simd`
selects the earlier kernel, and the paired runs below are that switch on
one build.

#### Kernels

One dispatch for all 32 heads, as the bridge issues it, run back to back
after a warm-up (medians of three runs of five dispatches):

| Dispatch | SIMD-group matrices | Tensor products | Ratio |
| --- | ---: | ---: | ---: |
| Global layer, 4,096 tokens after 28,672 | 192.5 ms | 46.9 ms | 4.1 |
| Local layer (window of 2,048), 4,096 tokens after 28,672 | 12.8 ms | 3.4 ms | 3.7 |
| Global layer, 4,096 tokens after 4,096 | 37.9 ms | 9.3 ms | 4.1 |
| Global layer, the first 4,096 tokens | 12.7 ms | 3.3 ms | 3.8 |
| Local layer, the first 4,096 tokens | 9.6 ms | 2.6 ms | 3.7 |
| Global layer, 300 tokens after 28,672 | 15.6 ms | 4.2 ms | 3.7 |
| Global layer, 40 tokens after 28,672 | 6.1 ms | 2.2 ms | 2.8 |
| Global layer, 9 tokens after 28,672 | 6.4 ms | 2.5 ms | 2.5 |

The SIMD-group kernel moves about 21 G query-key pairs a second whatever the
shape. In the long global dispatch, 4.03 G pairs are 1.03 trillion
floating-point operations in each of S and P V; alone, each product takes
about 18.5 ms, 56 TFLOP/s, the rate of the FP16 weight products above. The
softmax, the barriers and the tiles at a block's edges are the other 10 ms.
Two things besides the products mattered:

- **One P V product for a tile.** Where no query's maximum grew after a
  tile's first 16 keys, which is most tiles of a long history, the 64
  weights are on one scale and P V is one product instead of four. The
  product adds its terms 16 at a time, so the result is the same to the
  bit; the long global dispatch went from 56 to 47 ms.
- **The softmax of a tile before one barrier.** Taking the four steps of
  the softmax together and the products after them gave the same bits 11%
  sooner than a barrier for every step.

Shapes measured and not kept: 64 queries on 8 SIMD groups (45.9 against 47.1
ms on the long global dispatch, slower in local layers and on short
histories), and 32 on 8 and 64 on 16 (slower everywhere). Dispatches under
about 2 ms are not timed reliably alone, and short prompts are decided by
the engine's follow-up turns below.

#### The same bits however a prompt is cut

A tensor product taken in two runs does not add up to the same bits as one,
unless the runs end at multiples of 16 keys: a 16-key P V product against
two runs split at any of its 15 places differed every time, and a 64-key
product equalled four of 16 and differed for every other split. A first
version of the kernel cut its steps where the keys stop being next to each
other in memory, at the first row of the chunk. It then gave the bits of
the whole prompt only when the chunks began at multiples of 16 positions,
and turns do not: a 2,100-token prompt taken 300 tokens at a time differed
from the first 2,048 taken whole by 0.07 in the ten largest logits (RMS;
0.006 at the median position) with FP16 activations and, through INT8
rounding, by 0.56 and one first choice in sixteen under W4A8.

The kernel therefore keeps tiles at multiples of 64 positions and steps at
multiples of 16 whatever the chunk, the block and the window. S is taken
piece by piece. A step that a chunk boundary or the lap of a ring cuts, or
that the block's last key ends early, has its 16 values gathered into
threadgroup memory, with zeros for the keys it lacks; a product reads the
same bits from there as from the buffer. The output of a query then depends
on its position and not on the chunks: the same 2,048 tokens whole, in
chunks of 512 and 128, and as the start of the 2,100-token prompt in chunks
of 300 give the same logits bit for bit, with FP16 activations and with
W4A8, and `make test_muse_flash_tensor` cuts a prompt at arbitrary places in
flat caches and in rings of 2,048, 96 and 50 positions. The SIMD-group
kernel counted its steps from a window's first key, which moves with the
chunk once a local layer's window is full; the tensor kernel's do not move.
The long global dispatch takes 1 to 2% longer than before the change (46.9
against 46.3 ms and 47.1 against 46.4 in alternating order) and the other
long ones the same; a short turn over a long history, whose last block is
all edges, takes 4 to 8% longer.

#### Accuracy

Against a double-precision reference, on the first, middle and last 64
queries of a 4,096-token chunk after 28,672 tokens, with random keys and
values and scores of the standard deviation given:

| Layer, score deviation | Output, RMS | Error of the SIMD-group kernel, RMS | Error of the tensor kernel, RMS | Largest error, both | Outputs that differ between them | Of those, by one unit in the last place |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Global, 3.9 | 0.180 | 3.9354e-5 | 3.9346e-5 | 0.00096 | 3.2% | 85% |
| Local, 3.9 | 0.251 | 5.4446e-5 | 5.4438e-5 | 0.00096 | 1.9% | 85% |
| Global, 1 | 0.0051 | 1.4820e-6 | 1.4826e-6 | 0.000015 | 7.7% | 90% |
| Global, 8 | 0.381 | 8.0705e-5 | 8.0706e-5 | 0.00097 and 0.00098 | 1.7% | 84% |

The two kernels are equally far from the reference, to four parts in ten
thousand of the error. Where they differ by more than a unit in the last
place the output is small (median magnitude 0.001 to 0.002 against 0.07 to
0.11 over all outputs), so the unit is. The largest difference between
them was one unit in the last place of an output near 1.4 in the global
layer and near 2.2 in the local one.

#### Logits and replies

The same builds with `MOIRAE_MUSE_FLASH=simd` and without, on the first
16,384 tokens of this repository's README as of `1b41779`, at every
sixteenth position:

| Tensor kernel against SIMD-group kernel, 1,024 positions | FP16 activations | W4A8 |
| --- | ---: | ---: |
| Same first choice | 99.90% | 95.4% |
| Margin where the choice differs, median and largest | 0.016 (one position) | 0.16 and 0.91 |
| Divergence of the distribution, mean | 0.00002 nats | 0.020 nats |
| Difference of the ten largest logits, RMS | 0.038 | 0.72 |
| Log-likelihood of the text per token | -1.4616 to -1.4619 | -1.4703 to -1.4677 |

With FP16 activations the change is smaller than what the 8-bit cache does
(99.80% and 0.061). The W4A8 column is not the kernel's error but W4A8's
own: rounding to INT8 turns a difference in the last place into code
steps, so two W4A8 runs that differ anywhere end as far apart as W4A8 is
from FP16 activations. Measured against FP16 activations, W4A8 is where it
was: 95.8% and 0.71 with both on the tensor kernel, 95.3% and 0.72 with
both on the earlier one. The single-token path does not use the kernel, and
768 tokens taken one at a time give the same logits bit for bit as before.

The greedy oracle, seven cases against the Hugging Face captures:

| Profile | SIMD-group kernel | Tensor kernel |
| --- | --- | --- |
| FP16 activations | 6 exact; 1 near-tie after 111 tokens (margin 0.03) | 7 exact |
| KIVI-8 G128 | 6 exact; 1 near-tie after 111 tokens (0.03): its default | 7 exact: opt-in |
| W4A8 | 3 exact; 4 part after 23 to 39 tokens (0.08, 0.23, 0.17, 0.11) | 3 exact; 4 part after 23 to 38 tokens (0.08, 0.33, 0.17, 0.11) |

`make test_muse_checkpoint` passes for every row, including the replay
that must reproduce the uninterrupted reply with FP16 activations. One case
that stops being a near-tie is not evidence of a better kernel; the errors
above are equal.

W4A8's arithmetic case leaves the oracle one token sooner with the tensor
kernel, at a margin of 0.33 where it was 0.23, and the oracle test's 0.25
limit for a near-tie called that a failure. The limit was set for FP16
activations, which part from a reference at 0.03. Over the 16,384 tokens,
W4A8's first choice differed from the FP16 profile's at 48 positions with
the SIMD-group kernel and 43 with the tensor kernel, and the token it
passed over led by more than 0.25 at 16 and 13 of them, by more than 0.5 at
4 and 2, by more than 1 at 2 and 1, and by 1.20 and 1.34 at most. A W4A8
divergence is above 0.25 one time in three, whatever the attention; that
all four fell below it before had one chance in five. The oracle test now
gives the W4A8 profile a near-tie limit of 1.5, which separates its
rounding from a broken engine and no longer fails by chance.

#### Prefill

`tests/benchmark_muse_w4a8.py --profiles
fp16:MOIRAE_MUSE_FLASH=simd,fp16,w4a8:MOIRAE_MUSE_FLASH=simd,w4a8` runs the
two kernels in each of two greedy builds, in rotation; at 8K the KIVI build
and its opt-in were in the same rotation. Every row is the median of three
runs at nominal thermal pressure before and after, 120 s apart at 32K and
60 s at 8K, with no other engine on the GPU. The replies of a variant were
identical across its runs.

| Prompt | Profile | SIMD-group kernel | Tensor kernel | Ratio | Reference metric, tensor | Decode after it |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 32,768 | FP16 activations | 54.939 s, 596 tok/s | 43.989 s, 745 tok/s | 1.25 | 97.3% | 26.73 and 26.62 tok/s over 64 |
| 32,768 | W4A8 | 37.470 s, 875 tok/s | 26.409 s, **1,241 tok/s** | 1.42 | 162.1% | 27.02 and 26.73 tok/s |
| 8,192 | FP16 activations | 10.540 s, 777 tok/s | 9.423 s, 869 tok/s | 1.12 | 113.6% | 28.49 and 28.39 tok/s over 128 |
| 8,192 | W4A8 | 6.867 s, 1,193 tok/s | 5.714 s, **1,434 tok/s** | 1.20 | 187.3% | 29.89 and 29.90 tok/s |
| 8,192 | KIVI-8 G128, local layers only | 10.577 s, 775 tok/s | 9.913 s, 826 tok/s | 1.07 | 108.0% | 29.98 and 29.94 tok/s |

The 32K prompt gives up 11.0 s with either kind of activations (10.95 and
11.06 s). The kernel times above put its attention at 14.5 s before, 10.7
in the global layers and 3.9 in the local ones, and at 3.7 s after. Decode
does not use the kernel and is unchanged.

The desktop was in use during these runs, which it was not for the W4A8
table above: the GPU time accounted to the window server and an editor came
to 70 to 80% of a 32K run's duration and 40 to 60% of an 8K run's
(`desktop_gpu_share` in the benchmark's output). The SIMD-group rows are 3
to 5% slower here than there (54.9 against 52.1 s and 37.5 against 36.0 s
at 32K, 10.5 against 10.1 s and 6.9 against 6.7 s at 8K). Both kernels of a
pair ran under the same load, so the ratios hold, and the rates are low if
anything.

Follow-up turns on a backend that has already answered (`--followups
128,512,2048`: a 300-token prompt, then each size twice; medians of six
turns from three sessions of each variant, 45 s apart):

| Follow-up turn | FP16 activations, SIMD-group | FP16 activations, tensor | W4A8, SIMD-group | W4A8, tensor |
| ---: | ---: | ---: | ---: | ---: |
| 128 tokens | 0.446 s, 287 tok/s | 0.439 s, 292 tok/s | 0.171 s, 749 tok/s | 0.165 s, 778 tok/s |
| 512 tokens | 0.699 s, 732 tok/s | 0.661 s, 774 tok/s | 0.438 s, 1,170 tok/s | 0.401 s, **1,277 tok/s** |
| 2,048 tokens | 2.615 s, 783 tok/s | 2.326 s, 880 tok/s | 1.707 s, 1,200 tok/s | 1.406 s, **1,457 tok/s** |

And over a long history (`--first 28672 --followups 40,300`; medians of
four turns from two sessions, 60 s apart), where a short turn's attention is
nearly all in the 13 global layers:

| Follow-up turn after 28,672 tokens | FP16 activations, SIMD-group | FP16 activations, tensor | W4A8, SIMD-group | W4A8, tensor |
| ---: | ---: | ---: | ---: | ---: |
| 40 tokens | 0.901 s | 0.845 s | 0.258 s | 0.194 s |
| 300 tokens | 0.811 s | 0.640 s | 0.560 s | 0.390 s |

The 300-token turn gives up 0.17 s and the 40-token turn 0.06 s with either
activations, which is 13 global dispatches at the kernel times above. (With
FP16 activations 40 tokens cost more than 300 because a prompt under 64
tokens takes the legacy matrix product.)

Meta's chart shows 1.4K, 1.5K, 1.4K, 1.3K and 1.2K tok/s at 128, 512, 2K,
8K and 32K tokens. W4A8 with the tensor attention reaches 0.78K, 1.28K and
1.46K on the warm follow-ups and 1.43K and 1.24K on the 8K and 32K prompts:
past the chart from 2K tokens up, with the desktop in use, and short of it
at 512 and 128 tokens, where what a turn pays whatever its length counts
(repacking every matrix is about 50 ms of the 128-token turn's 165). It is
still not the same experiment: Meta's engine was not run here, and its
chart names neither the checkpoint nor the machine's memory. Of the 26.4 s
the 32K W4A8 prompt now takes, the linear layers are about 19 s by their
kernel rates and attention 3.7 s.

#### KIVI-8 G128

The KIVI profile's 13 global layers are packed and have no tensor kernel.
Its 39 local layers are FP16 and can take it, but the profile's output
would change, so they keep the SIMD-group kernel unless
`MOIRAE_MUSE_FLASH=tensor` is set. By default the profile's logits are the
same bit for bit as before the kernel existed, on six dumps.

With the switch set, the 8K prompt above takes 9.913 s where it took 10.577
(the local layers are 0.87 s of that prompt's 1.53 s of attention), the
seven oracle cases are exact where one was a near-tie, and the checkpoint
tests pass. Its logits stay as close to the FP16 cache's as they were
(0.057 over the ten largest with both on the tensor kernel, 0.061 with both
on the earlier one). Against its own default they move by 0.060, with the
same first choice at 99.80% of positions and a log-likelihood of the text
that is the same within its error (-1.4612 and -1.4618, ±0.0004). At 32K
the local layers are 3.9 s of attention, of which the tensor kernel would
take 2.8. The global layers, which are the rest, need a dense FP16 copy of
the packed keys to take it too, as Qwen's tensor attention has; that is not
built. The default stays as it is until that is decided, because it changes
the profile's output.

### RWKV-7 1.5B recurrent Metal decoder

The 1.5B FP16 and selective Q8_0 paths were measured on the same M5 Max with
the committed two-token oracle prompt (`33155, 40213`) and eight generated
tokens. Runs were serialized and assert exact Phase 2 token IDs; these figures
measure the native Metal decoder before Phase 5 session/frontend overhead.

| Model | Precision | Prefill (tok/s) | Decode (tok/s) | State | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| RWKV-7 1.5B | FP16 | 4.8 | 9.1 | 12.98 MB | 359 dispatches/generated token, zero-copy AOT |
| RWKV-7 1.5B | Q8_0 | 5.9 | 9.6 | 12.98 MB | 144 dense projection tensors quantized; 1.92 GB file |

Both paths generated exactly
`45, 40213, 363, 11, 6884, 261, 24242, 57260`. FP16 selected logits remain
within `2e-3` of the official eager oracle. Q8_0 preserves greedy IDs rather
than exact logit parity. RWKV uses constant recurrent state and no attention KV
cache, so decode work and state size do not grow with token history.

After recurrent-buffer reuse and direct transposed low-rank projections, two
serialized runs of the same eight-token native test on the same machine
measured FP16 at 17.17–17.19 decode tok/s and Q8_0 at 16.29–17.97 decode
tok/s. The immediately preceding single-run baselines were 9.08 and 9.62
tok/s respectively. These short runs are indicative, not a product benchmark.
Both optimized paths retained exact greedy IDs, 359 dispatches per token,
and zero new Metal buffers during the measured decode after prefill (down from
2,864 buffers across eight tokens). Reusable buffers remain resident. At that
benchmark revision, snapshot loading temporarily allocated a complete state
payload to avoid partial mutation on failure; the current loader validates the
payload size and reads directly into the reserved state arrays. Peak RSS was
not measured for this comparison.

Submitting independent projections in one concurrent command buffer, and
fusing the FFN key, ReLU-square and value projections into a second GPU
submission, reduced command buffers from 359 to 121 per generated token while
dispatches stayed at 359. The same eight-token native test then measured FP16
at 36.3–36.5 decode tok/s and Q8_0 at 40.3–40.4 tok/s (two serialized runs
each; previous 17.2 and 16.3–18.0). Logits are unchanged: FP16 selected logits
and both greedy sequences matched exactly, and the decode test asserts 968
command buffers and zero new Metal buffers for the eight generated tokens.
The remaining cost is per-submission latency (about five waits per layer), so
further gains would need CPU-side normalization, mixing and WKV readout moved
onto the GPU. These short runs are indicative, not a product benchmark.

**Whole-model GPU forward pass.** That remaining cost was removed by moving everything onto the
GPU (`engines/rwkv7/backend/rwkv7_forward.m`, kernels in `rwkv7_state.metal`): a token is one
command buffer of about 500 dispatches, the recurrent state is shared memory the GPU updates in
place, and a prompt is run up to 16 tokens at a time so that each weight is read once per batch.
`tests/bench_rwkv7.c` measures a 512-token prompt and then 64 greedy tokens (M5 Max, serialized):

| Precision | Prefill (tok/s) | Decode (tok/s) | Before (prefill / decode) |
| --- | ---: | ---: | ---: |
| FP16 | about 1,490 | about 142 | about 35 / 36 |
| Q8_0 | about 1,360 | about 205 | about 35 / 40 |

Decode is close to the memory limit: the large projections move the 2.9 GB of weights in about
4.8 ms of each 7 ms token (about 600 GB/s), and removing them leaves 1.4 ms of small kernels.
Prefill multiplies the weights of FP16 projections by the 16 tokens of a batch on the matrix units
(`simdgroup_matrix`, half weights times float activations, staged in threadgroup memory with
contiguous reads); that took prefill from 740 to 1,490 tokens/s once a first version that loaded
tiles straight from memory (985) showed the strided reads were the limit. The projections now take
about 7 ms of each 16-token batch against about 5 ms to read the weights. Q8_0 prefill (660 before)
uses the same kernel with the weights dequantized into a float tile, so its products match the
single-token kernel. The first-stage low-rank matrices are kept transposed (50 MB) because
reading them as stored took 1.5 ms of each decode token. Logits match the earlier implementation to 1e-4 over 300
tokens, the eight greedy IDs are unchanged, and `test_rwkv7_decode` also checks that batched
prefill equals one token at a time and that a real 1,280-token tool prompt gives finite logits.
Metal's fast-math `tanh` returns NaN for large inputs, so the kernel clamps its input.
In use, a Continue CLI case through the gateway takes about 6 s instead of 54 s.

For snapshot AOT identity, a separate CommonCrypto SHA-256 benchmark compared
serialized `pread` sizes on the same M5 Max, with warm filesystem cache and
three runs per size. The FP16 AOT took 1.008–1.018 s with 64 KiB reads and
0.992–0.995 s with 256 KiB reads; Q8_0 took 0.631–0.634 s and 0.622–0.625 s,
respectively. All digests matched. The 256 KiB buffer is temporary, increasing
buffer memory by 192 KiB (the shipped code in `rwkv7_model.m` reads in 16 KiB pieces); cold-cache and end-to-end startup were not measured.
A separate mmap-based benchmark was only slightly faster and raised the
standalone process's peak RSS to approximately the file size, so the engine
retains buffered reads. These timings are indicative, not a general guarantee.

### Serialized Qwen and DeepSeek comparison

Fresh backends were run one at a time on an M5 Max, each with a 32-token
generation cap and `--shutdown-on-complete`. Qwen received 1,452 prompt tokens;
DeepSeek received 1,438 because its tokenizer and chat template differ.

| Model | Precision | Prefill (tok/s) | Decode (tok/s) |
| --- | --- | ---: | ---: |
| Qwen 2.5 32B | FP16 | 156.67 | 6.72 |
| Qwen 2.5 32B | Q8_0 | 220.90 | 8.31 |
| DeepSeek-R1-Distill-Qwen-32B | FP16 | 144.83 | 6.64 |
| DeepSeek-R1-Distill-Qwen-32B | Q8_0 | 208.86 | 8.17 |
| Qwen 2.5 32B | Q4_K_M | 224.72 | 9.59 |
| DeepSeek-R1-Distill-Qwen-32B | Q4_K_M | 264.64 | 9.43 |

All six runs produced plausible text. This is one serialized trial per
configuration, not a repeated or interleaved comparison. In particular,
short-prompt prefill results are not representative because batches below 64
tokens use the legacy SIMD path rather than Metal 4 MPP GEMM.

### Decode kernel rework (Qwen 2.5 32B and DeepSeek-R1 32B)

Three decode-path changes, measured on an M5 Max with `tests/decode_regression.py`
(48 generated tokens per prompt, fresh backend per prompt, one run each):

- **Q8_0 GEMV:** each lane loads four weight bytes and four activations at a
  time instead of one.
- **Q4_K_M GEMV (Q4_K and Q6_K):** block scales are read once into registers
  and weights are loaded four bytes at a time; the per-weight arithmetic is
  unchanged.
- **Decode attention:** the serial per-head walk over cached tokens became
  three parallel passes (scores, softmax, weighted value sum).

Decode throughput in tok/s, before -> after. "Short" is the three short
prompts (all within 0.4 tok/s of each other); "long" is the 1,452-token
(Qwen) or 1,438-token (DeepSeek-R1) repeated-sentence prompt.

| Model | Precision | Short context | Long context |
| --- | --- | ---: | ---: |
| Qwen 2.5 32B | FP16 | 7.5 -> 7.7 | 6.70 -> 7.12–7.52 |
| Qwen 2.5 32B | Q8_0 | 10.6 -> 15.4 | 8.21 -> 14.57 |
| Qwen 2.5 32B | Q4_K_M | 12.8 -> 19.8 | 9.51 -> 18.21 |
| DeepSeek-R1-Distill-Qwen-32B | FP16 | 7.7 -> 7.9 | 6.62 -> 7.08–7.52 |
| DeepSeek-R1-Distill-Qwen-32B | Q8_0 | 10.5 -> 15.4 | 8.01 -> 14.57 |
| DeepSeek-R1-Distill-Qwen-32B | Q4_K_M | 12.9 -> 19.6 | 9.35 -> 17.41 |

The FP16 long-context range covers two separate runs; the other figures
repeated within about 2%. All six backends generated exactly the same token
IDs as before on all four prompts. That is a regression check against the previous kernels, not against
a reference implementation. The decode figures in the serialized comparison
above predate this change. Removing the per-stage memory barriers was also
tried and made no measurable difference, so they were kept.

### DeepSeek-V2-Lite-Chat (MLA + MoE, FP16)

Fresh backends were run one at a time on an M5 Max with the same
repeated-sentence prompt as the serialized comparison above (1,438 prompt
tokens), a 32-token generation cap, and `--shutdown-on-complete`. Both prefill
paths matched Hugging Face greedy token IDs on five oracle prompts, including
this one (`make test_deepseek_v2_oracle`).

| Prefill path | Trial | Prefill (tok/s) | Decode (tok/s) |
| --- | --- | ---: | ---: |
| Batched (default) | 1 | 1452.00 | 32.89 |
| Batched (default) | 2 | 1363.61 | 32.96 |
| Batched (default) | 3 | 1423.15 | 32.88 |
| Batched (default) | 4 | 1439.31 | 32.96 |
| Per-token (`MOIRAE_DEEPSEEK_V2_DISABLE_BATCHED_PREFILL=1`) | 1 | 53.32 | 32.82 |

Batched prefill processes up to 512 prompt tokens per chunk. Dense
projections, attention scores and the latent weighted sum use the Metal 4
tensor GEMM; routed experts are grouped by expert with one CPU readback per
MoE layer per chunk. The per-token path runs one decode-style forward pass per
prompt token and is kept for devices without Metal 4 and for tensor dumps.
Prefill time includes computing the first output token, and these runs had
the weight file already in memory. The numbers are not a model-to-model
comparison: DeepSeek-V2-Lite activates about 2.4B of its 15.7B parameters per
token, against a dense 32B model above.

### Kanana-2 30B (MLA + MoE, FP16)

Fresh backends were run one at a time on an M5 Max with the repeated-sentence
prompt (1,441 prompt tokens with this tokenizer and chat template), a 32-token
generation cap, and `--shutdown-on-complete`. The weight file was already in
memory. The default path matched Hugging Face greedy token IDs on five oracle
prompts in eight consecutive runs (`make test_kanana_oracle`).

| Prefill path | Trial | Prefill (tok/s) | Decode (tok/s) |
| --- | --- | ---: | ---: |
| Batched (default) | 1 | 683.25 | 20.20 |
| Batched (default) | 2 | 681.71 | 20.20 |
| Batched (default) | 3 | 681.00 | 20.19 |
| Batched (default) | 4 | 679.86 | 20.19 |
| Per-token (`MOIRAE_KANANA_DISABLE_BATCHED_PREFILL=1`) | 1 | 32.38 | 20.13 |

The model activates about 3B of its 30B parameters per token. The kernels are
the DeepSeek-V2-Lite ones with new sizes and routing; nothing has been tuned
for this model. On the per-token path one oracle prompt diverged from the
reference after 23 matching tokens, at a step where the reference scored the
engine's token 0.23 logits below its own choice.

### Granite 4.2 8B and 30B (dense, FP16)

Fresh greedy backends were run one at a time on an M5 Max with the
repeated-sentence prompt (1,448 prompt tokens with this tokenizer and chat
template) and `--shutdown-on-complete`; the generation cap was 128 tokens for
the 8B and 64 for the 30B. The weight files were already in memory.

| Size | Trial | Prefill (tok/s) | Decode (tok/s) |
| --- | --- | ---: | ---: |
| 8B | 1 | 1,120.82 | 26.35 |
| 8B | 2 | 1,101.43 | 25.57 |
| 8B | 3 | 1,102.09 | 26.58 |
| 30B | 1 | 358.46 | 7.52 |
| 30B | 2 | 386.73 | 7.92 |
| 30B | 3 | 385.10 | 7.85 |

Both sizes were compared with Hugging Face greedy token IDs on five oracle
prompts (`make test_granite_8b_oracle`, `make test_granite_30b_oracle`). The 8B
matched on all five. The 30B matched on four; on the fifth it diverged after 13
matching tokens at a step where the reference scored the two tokens exactly
equal.

The kernels are the DeepSeek-R1 FP16 ones with new sizes; nothing has been
tuned for these models. Decode reads all layer and output weights once per
token; the backend reported 410-435 GB/s of memory traffic for either size.

### Granite 4.2 30B Extended KIVI-8 G128

The two Extended profiles use the same Q4_K_M checkpoint. The KIVI profile
stores post-RoPE keys per channel over 128 positions, and values per position
over the 128 channels of a KV head. A block per head is 16,384 unsigned codes
and 128 FP16 (step, minimum) pairs. Each layer also has two 128-row FP16 rings.
At 524,288 active tokens the two planes map 70,900,514,816 bytes
(66.03125 GiB). Another 10 GiB holds one layer's dense K/V and the hidden
and normalized prompt states. The M5 Max backend reported a 95,500.2 MiB
total budget including weights. Managed compaction still starts at 262,144.
The CPU/Metal attention check covers the final slot. In one full-model
smoke run at 32,758 tokens, the enlarged mapping produced the same 96
token IDs as the earlier build at 22.48 tok/s (492.98 effective GB/s).
This is not a 512K full-model quality or throughput measurement.

During prefill only **prior** history is expanded; tokens of one submission attend to the new
FP16 states across all chunks before the layer is packed.

In Metal 4 prefill the value product reads the staging buffer directly,
without a strided transpose into threadgroup memory. Keeping the output
accumulator in registers allows 32 queries instead of 16 per tile, still
reducing 32 keys at a time. For one layer with 2,048 new positions after
30,720 earlier ones, this took 59.69 ms instead of 155.52 ms. All outputs
matched on five synthetic shapes, including non-aligned prefixes and
partial tiles. Running the whole inner dimension of the predecoded MLP
product in one MPP call looked promising on small matrices but slowed the
32,768-wide down projection, so the 32-column loop stays.

Decode does not expand the cache. Each group of 128 threads shares a KV head
across four queries. Folding key scales into the queries and value scales into
the softmax weights avoids reconstructing every coordinate. Four-channel K
and four-position V loads are contiguous across lanes. At 32K, the split
pass alone over 64 layers of a synthetic cache took 10.49 ms with 32 ranges,
9.65 ms with 40 and 11.86 ms with 64. The merge uses four partial sums per
channel. The 40-range cap is for the M5 Max, not a property of KIVI.

The remaining bottleneck after a long prefill was the weight products.
Packing the Q4_K scales, minima and codes into word operations before widening
helped especially under thermal pressure. In a separate alternating test just
after a 32K prefill the 449 products took 44.26 and 45.99 ms before, 40.02
and 41.10 ms with the Q4_K change alone. The final implementation also
unpacks Q6_K codes as words, retaining unaligned loads for the 210-byte
stride. Load order mattered: moving the Q6_K scales before the code loads
changed 416 of 5,212,160 projected FP16 values for a fixed input. With the
code loads first, all matched the ordinary products bit for bit. The five
installed greedy prompts matched Extended on all 160 generated tokens.
This is a comparison to the **Q4** backend, not to an unquantized checkpoint.
In a separate direct-answer check both profiles retrieved an early code
from 8,140- and 32,710-token prompts and a different identifier from that
same history on the next turn. All four answers per profile matched exactly.

**Apple M5 Max, 40 GPU cores, 128 GiB, 2026-12-26.** Medians of three
pairs per condition, 96 generated tokens each. These measurements predate
the active-window increase: both builds allowed 278,528 active tokens,
mapping 35.09375 GiB for KIVI and 68 GiB for FP16. A previous run interrupted
by laptop sleep was discarded. No sleep or wake events occurred during the
reruns. The two profiles and the restarts produced the same token IDs for
each benchmark prompt.

| Active tokens | Cache | Prefill (s) | Decode (tok/s) | Effective GB/s | % of 614 GB/s | Elapsed (s) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1,452 | FP16 | 3.83 | 25.60 | 457.72 | 74.55% | 8.00 |
| 1,452 | KIVI-8 | 3.25 | 27.98 | 495.31 | 80.67% | 7.11 |
| 32,758 | FP16 | 135.09 | 10.52 | 274.50 | 44.71% | 144.67 |
| 32,758 | KIVI-8 | 100.02 | 21.91 | 480.49 | 78.26% | 104.84 |
| 32,758 | FP16, restart after 60 s | 135.08 | 9.57 | 249.76 | 40.68% | 212.92 |
| 32,758 | KIVI-8, restart after 60 s | 101.83 | 20.05 | 439.84 | 71.63% | 171.02 |

Both direct KIVI medians cleared 66%. At 32K, decoding was 2.08 times as
fast as FP16-cache Extended. Restarting **did not help this workload**:
KIVI finished at thermal pressure 0 instead of 2 but decoded 8.5% more
slowly. Its 4,445,438,024-byte checkpoint took 1.80 s to save and 1.65 s
to restore; the 8,587,313,224-byte FP16 checkpoint took 3.50 s and 3.23 s.
All six restarts replayed zero tokens. Elapsed time includes process startup
and shutdown, plus the save, wait and restore when requested. Keep suspension
opt-in for releasing memory, not as a throughput optimization.

**Method.** From `moirae/`, with the shared 30B assets in `MOIRAE_PATH`
(default `~/.moirae`):

```sh
make granite_30b_512k_q4_k_m granite_30b_512k_kivi8_g128_q4_k_m SAMPLING=-DMOIRAE_SEED=21
python3 tests/benchmark_granite_kivi.py --profile paired --context both --trials 3 --tokens 96 --cooldown 60
python3 tests/benchmark_granite_kivi.py --profile paired --context 32k --trials 3 --tokens 96 --cooldown 60 --suspend-seconds 60
```

Each run uses a fresh session with temperature 1, top-k off and top-p 0.95.
The profiles alternate order between pairs. The 60-second gaps separate
runs. The first command decodes immediately after prefill. The second
saves a checkpoint **before emitting any tokens**, exits both processes,
waits 60 seconds and launches new processes for the same request. The
benchmark checks that the resumed engine prefills zero tokens and logs a
digest of each reply's token IDs. It reports checkpoint I/O, wait time
and total elapsed time separately. Decode includes CPU sampling and
output notifications; the resumed numbers are not pooled with the direct ones.

Count 17,486,661,888 bytes per step for the actual weight tensors and one
embedding row, with no padding. Add the live KV bytes
before each step. At `n` preceding tokens, FP16 reads `64 * 1024 * 4 * n`
bytes. KIVI has `r = n % 128 + min(n, 128)` raw rows across K and V and reads
`64 * 1024 * (2*r + (2*n - r) * 132/128)` bytes including metadata.
Divide the sum over the reply by elapsed decode seconds and `1e9`. This is
**effective decimal GB/s**, not a hardware DRAM counter. No repeated loads,
scratch traffic or prefill bytes are credited. Both KIVI medians must reach
405.24 GB/s (66% of 614 GB/s); these are short replies, not sustained rates.

### Granite 4.2 8B TransMLA (experimental, 50% K/V cache)

#### Improved CARE-E: same byte budget, different latent precision

On an M5 Max, both exports used the same 16 local 256-token calibration
chunks, frequency folding of 4 and the original FP16 model weights. Instead
of fitting a new projection on 512 examples, the converter projects the
original K/V weights onto the leading activation directions. No fine-tuning.
The FP16 version used 305-435 K ranks and 461-591 V ranks, totaling 896 in
each layer. INT8 and INT4 shared one normalized FP16 AOT, with 768-822 K
and 970-1,024 V ranks totaling 1,792. Both have 128 FP16 RoPE coordinates.
All three **live cache files measured 10,737,418,240 bytes** at 131,072
capacity, versus 21,474,836,480 for GQA. This does not halve total memory:
the AOTs were 17.59 and 18.13 GiB respectively, and the low-bit prefill
expands one layer of keys into scratch also used for transposing values.

The INT4 trial changed only the cache encoding relative to INT8. Four
signed codes use 16 bits, plus 16 bits for a shared scale. The largest
magnitude maps to -8; the scale can be negative. The 448 groups occupy
896 bytes of codes and 896 bytes of scales, plus 256 bytes for RoPE per
layer/token. Of the 40 layers, 25 have a group crossing the K/V boundary.
This is eight effective bits per latent including scales.

| Profile | Reference next-token matches | Exact native greedy continuations | 8K prefill | 32K prefill |
| --- | ---: | ---: | ---: | ---: |
| Granite FP16 GQA | 160/160 | 5/5 | 1,267.39 tok/s | 488.36 tok/s |
| Improved CARE-E FP16 | 127/160 | 0/5 | 492.27 tok/s | 213.36 tok/s |
| Improved CARE-E INT8 | 150/160 | 0/5 | 415.90 tok/s | 157.99 tok/s |
| Improved CARE-E INT4 | 151/160 | 0/5 | 412.64 tok/s | 163.00 tok/s |
| Calibrated INT8 GQA (PyTorch control only) | 158/160 | not run | not run | not run |

The first metric scores each prediction given the **correct** preceding
tokens in PyTorch with eager attention, not the model's own continuation.
The GQA INT8 control uses fixed per-channel scales (160 KiB outside the
cache). Native INT4 first differed from the reference after 19, 5, 24, 2
and 7 matching tokens on the five oracles, compared with 19, 5, 22, 2 and
7 for INT8. One more correct prediction out of 160 does not establish a
quality advantage.

All four native builds returned exactly the six token IDs for `VIOLET-7391`
in three direct-answer prompts: 8,152 tokens with 9 or 151 filler repetitions
after the code, and 32,749 tokens with 8 after it. The table shows the
near-end cases, one run per profile in the INT4 comparison. At 32K the
six tokens took 0.416 s for GQA, 2.699 s for FP16 CARE-E, 3.051 s for
INT8 and 3.355 s for INT4. These are not sustained decode benchmarks.
No retrieval test at 131K was performed.

Use [the two improved exports](README.md#granite-42-8b-transmla-experimental-50-kv-cache)
with the same corpus and the ordinary Granite 8B oracles. From `moirae`:

```bash
python3 tests/benchmark_granite_transmla_quality.py --calibration-file calibration.txt
make granite_8b_backend_fp16 granite_8b_session_create \
    granite_8b_input_frontend granite_8b_output_frontend \
    granite_8b_transmla_fp16 granite_8b_transmla_int8_fp16 granite_8b_transmla_int4_fp16 \
    GRANITE_THINKING=0 SAMPLING=-DMOIRAE_TEMPERATURE=0
for profile in gqa care-e-fp16 care-e-int8 care-e-int4; do
    python3 tests/benchmark_granite_transmla.py "$profile" 8192 --needle-distance 256
    python3 tests/benchmark_granite_transmla.py "$profile" 8192 --needle-distance 4096
    python3 tests/benchmark_granite_transmla.py "$profile" 32768 --needle-distance 238
done
```

For the free-running oracle check, rebuild with `GRANITE_THINKING=1` and
the same greedy sampling flag. Run
`python3 tests/test_greedy_oracle.py --engine granite-8b-transmla-int4`
(or `granite-8b-transmla-int8` / `granite-8b-transmla` for INT8 / FP16).
The measured divergences are expected to give a nonzero exit status.

#### Earlier conversions (superseded)

These historical runs predate fixes to prompt-buffer reuse between chunks,
the FP16 score matrix's cache row stride and uneven V ranks. They cannot
isolate conversion quality. The initial joint K/V profile used an
896-dimensional latent and a 128-dimensional decoupled RoPE key. Its
converted AOT was 17.9 GiB versus 16.4 GiB ordinary FP16.

The evaluated conversion used 64 local 256-token calibration samples, exact
per-layer covariance eigensolves, RoRoPE/FreqFold, balanced K/V PCA and no
fine-tuning. Mean retained joint activation energy was 97.81%; layer 39 was
the lowest at 96.07%.

| Context | Profile | Prefill | Decode |
| ---: | --- | ---: | ---: |
| 8,152 | Granite 8B | 1,285.55 tok/s | 23.26 tok/s |
| 8,152 | TransMLA | 428.74 tok/s | 8.43 tok/s |
| 32,749 | Granite 8B | 524.95 tok/s | 14.53 tok/s |
| 32,749 | TransMLA | 175.02 tok/s | 1.95 tok/s |

Paired direct-answer retrieval tests put `VIOLET-7391` 256 tokens from the
end of a repeated 8K prompt. Ordinary Granite returned the exact code, while
TransMLA echoed the prompt and did not return the code. At 32K, ordinary
Granite also failed the retrieval and continued the repeated filler; TransMLA
again continued the filler. Five existing Granite 8B Hugging Face greedy
oracles all diverged from the TransMLA conversion at token zero.

These measurements did **not** pass the no-fine-tuning quality gate.
The 128K benchmark was not run because
the 32K result already failed and was 3.0x slower in prefill and 7.5x slower
in decode.

A covariance-aware follow-up split the 896-value latent into separate K and V
factors. CARE-U used 448 + 448 values in every layer. It was calibrated from
16 256-token spectral samples and 2 256-token ridge-solve samples. The sampled
relative reconstruction error was 2.28%/3.71% for K (mean/max) and
6.29%/9.29% for V.

CARE-E kept the same global and per-layer 896-latent budget but allocated one
rank at a time to the K or V tensor with the largest normalized marginal
spectral energy. Its 40 layer allocations ranged from 305/591 to 435/461
K/V ranks, and every layer stored 896 latent values. Sampled reconstruction
error was 3.52%/5.27% for K and 4.38%/6.66% for V.

| 8,152-token profile | Prefill | Decode |
| --- | ---: | ---: |
| CARE-U (448 K + 448 V) | 505.67 tok/s | 7.14 tok/s |
| CARE-E (305-435 K + 461-591 V) | 496.44 tok/s | 7.09 tok/s |

Both CARE profiles failed the same near-needle 8K direct-answer gate. They
generated repetitive fragment tokens and did not contain `VIOLET-7391`;
CARE-U also diverged from the Hugging Face short-prompt reference at token
zero when evaluated in a separate PyTorch reconstruction. No 32K run was
made with those ridge-fit CARE exports.

### Granite 4.0 H Small (Mamba2 + attention hybrid, MoE, FP16)

Fresh greedy backends were run one at a time on an M5 Max with the
repeated-sentence prompt (1,463 prompt tokens with this tokenizer and chat
template), a 64-token generation cap, and `--shutdown-on-complete`. The weight
file was already in memory.

| Prefill path | Trial | Prefill (tok/s) | Decode (tok/s) |
| --- | --- | ---: | ---: |
| Batched (default, 512-token chunks) | 1 | 870.49 | 20.26 |
| Batched (default, 512-token chunks) | 2 | 867.42 | 20.27 |
| Batched (default, 512-token chunks) | 3 | 865.36 | 20.26 |
| Batched, 100-token chunks | 1 | 389.18 | 20.25 |
| Per-token (`MOIRAE_GRANITE_H_DISABLE_BATCHED_PREFILL=1`) | 1 | 23.30 | 20.27 |

All five runs generated the same 64 tokens. There is no reference oracle for
this prompt, so that agreement shows the three prefill paths are consistent
with each other, not that they are correct at this length. Against Hugging
Face greedy token IDs on four shorter prompts (31 to 290 prompt tokens,
`make test_granite_h_oracle`), the default path and 7-token chunks matched on
all four; the per-token path matched on three and diverged on the fourth at the
first generated token, where the reference scored the two tokens 0.08 apart.

Nothing has been tuned for this model. The Mamba state is 151 MB per session
regardless of context length.

### Mamba-Codestral-7B (pure Mamba2)

The Granite 4.0 H engine built without attention or feed-forward blocks.
M5 Max, 2,344 prompt tokens (the repeated-sentence prompt in this tokenizer),
greedy, 128-token cap.

| Weights | Size (GB) | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: | ---: |
| FP16 | 14.6 | ~1,850 | ~36.7 |
| Q8_0 | 7.8 | ~1,620 | ~63 |
| Q4_K_M | 4.4 | ~1,670 | ~86 |

Decode speed does not depend on the context length: there is no attention, so
a token costs the same after 2,344 tokens as after 13 (36.3 tok/s in FP16).
The Hugging Face reference took 21 minutes for the 16 tokens of the long
prompt's oracle.

### Zamba2-7B-Instruct (Mamba2 with shared attention blocks)

The Granite 4.0 H engine built for Zamba2. M5 Max, 2,351 prompt tokens,
greedy, 128-token cap.

| Weights | Size (GB) | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: | ---: |
| FP16 | 14.7 | ~860-970 | ~21.6 |
| Q8_0 | 7.8 | ~790 | ~32 |
| Q4_K_M | 4.5 | ~840 | ~38 |

It is slower than Mamba-Codestral-7B (36.7 tok/s in FP16) at the same size
because 13 of its 81 layers also run a transformer block whose projections
are 7,168 wide. Decode is 23.7 tok/s at 20 tokens of context, so the 13
attention layers cost about 9% by 2,351 tokens.

### Jamba v0.1 (Mamba 1 + attention, MoE)

The Granite 4.0 H engine built for Jamba. M5 Max, 1,434 prompt tokens,
greedy, 128-token cap, two runs each.

| Weights | Size (GB) | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: | ---: |
| Q8_0 | 54.8 | ~516 | ~23.5-24.1 |
| Q4_K_M | 31.3 | ~556-576 | ~36 |

A 51.6B-parameter model decodes this fast because most of it is experts:
each token uses two of sixteen in the odd layers, so about 10 GB of the Q8_0
file is read per token. Q4_K_M reaches 47 tok/s at six tokens of context.
FP16 (103 GB) does not run on this machine.

### BitNet b1.58 2B (ternary weights)

Fresh greedy backends were run one at a time on an M5 Max with the
repeated-sentence prompt (1,437 prompt tokens with this tokenizer and chat
template), a 256-token generation cap, and `--shutdown-on-complete`.

| Ternary product kernel | Trial | Prefill (tok/s) | Decode (tok/s) |
| --- | --- | ---: | ---: |
| Bit masks and popcount, one SIMD group per row (current) | 1 | 249.66 | 161.79 |
| Bit masks and popcount, one SIMD group per row (current) | 2 | 248.90 | 161.55 |
| Bit masks and popcount, one SIMD group per row (current) | 3 | 248.50 | 161.37 |
| Bit masks and popcount, one thread per row | 1 | 70.97 | 61.53 |
| Two-bit codes multiplied by 8-bit inputs, serial argmax | 1 | 172.50 | 70.15 |

Those figures predate chunked prefill, when the prompt was processed one
token at a time. Decode speed falls as the context grows; these figures are
at about 1,440 to 1,700 tokens.

Every kernel now takes a chunk of tokens (128 by default,
`MOIRAE_BITNET_PREFILL_CHUNK` to lower it), and decoding is the one-token
case of the same kernels:

| Model | Prefill before (tok/s) | Prefill now (tok/s) | Decode now (tok/s) |
| --- | ---: | ---: | ---: |
| BitNet b1.58 2B | ~249 | ~1,407 | ~158 |
| Falcon3 10B 1.58bit | ~117 | ~361 | ~87.6 |

Prefill is limited by the popcount work rather than by dispatch overhead: a
chunk of 16 already reaches about 1,060 and 344 tok/s. Putting tokens along
the thread-group grid's first axis, so neighbouring groups read the same
weight row, was worth 8% (BitNet) and 40% (Falcon3) at a chunk of 64. A kernel
that handled four tokens per thread group to load each mask once was 10%
slower and was dropped.

A token's arithmetic does not depend on the chunk size: chunks of 1, 7 and
128 give the same oracle results on both models, and chunks of 1 and 64 gave
bit-identical final hidden states over 35 steps. The kernels are built with
`-fno-fast-math`. With fast-math, restructuring the kernels changed the final
hidden state by about 0.015 and moved one oracle step, because the compiler
reordered floating-point sums differently; without it the previous and the
chunked code are bit-identical. It costs about 2% of decode speed.

In the first version a decoded token took 14.3 ms: about 6.5 ms in an argmax
over the 128,256 logits that ran on one GPU thread, 3.3 ms in the ternary
products, 1.6 ms in attention and 1.1 ms in the FP16 output projection. The
current version uses a threadgroup-wide argmax and popcount products. All
three versions generated identical tokens.

The engine was compared with Hugging Face greedy token IDs (FP32 reference) on
five prompts (`make test_bitnet_oracle`). It matched on four, including the
1,437-token one, and diverged on the Korean prompt after 12 matching tokens,
at a step where the reference scored the two tokens 0.06 apart.

### Falcon3 10B 1.58bit (ternary weights)

The same engine built for `tiiuae/Falcon3-10B-Instruct-1.58bit`, measured the
same way with a 1,442-token prompt and a 128-token generation cap.

| Trial | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: |
| 1 | 117.01 | 88.59 |
| 2 | 116.87 | 88.54 |
| 3 | 116.44 | 88.26 |

Against Hugging Face greedy token IDs (FP32 reference on MPS) on five prompts
(`make test_falcon3_oracle`), it matches on two, including the 1,442-token
one. On the other three it diverges at near-ties: at the first generated
token (margin 0.04), after 1 token (0.07) and after 15 tokens (0.10). Before
the kernels were built without fast-math it matched on three, with
divergences at margins of 0.04. Small numerical differences can move an activation across an
8-bit rounding boundary, so near-ties are expected to resolve differently more
often here than in the FP16 engines.

### Q8_0 quantized from the original checkpoints

Fresh greedy backends, one at a time on an M5 Max, on each engine's
repeated-sentence prompt (about 1.44K tokens), weights already in memory.
FP16 figures are from the sections above or re-measured in the same session.

| Engine | Weights FP16 -> Q8_0 (GB) | Prefill FP16 -> Q8_0 (tok/s) | Decode FP16 -> Q8_0 (tok/s) |
| --- | --- | --- | --- |
| Granite 4.2 8B | 17.6 -> 9.3 | ~1,100 -> ~1,065 | ~26 -> ~49.6 |
| Granite 4.2 30B | 58.6 -> 31.1 | ~375 -> ~385 | ~7.8 -> ~16.3 |
| Granite 4.0 H Small | 64.4 -> 34.2 | ~868 -> ~855 | 20.3 -> 26.8 |
| Kanana-2 30B | 61.3 -> 32.8 | ~670 -> ~675 | 20.0 -> 21.6 |
| DeepSeek-V2-Lite | 31.4 -> 16.7 | ~1,370 -> ~1,540 | 32.8 -> 36.1 |

Decode nearly doubles for the dense Granite 4.2 models, where it is limited by
reading every weight once per token. The mixture-of-experts engines read only
the routed experts, so their decode is limited by kernel and dispatch time and
gains much less; their Q8_0 kernels are unoptimized.

Greedy token IDs against the FP16 Hugging Face oracles
(`--precision q8_0`):

- Granite 4.2 8B: all five prompts match. 30B: four match, one diverges after
  8 tokens at a 0.06 near-tie.
- Granite 4.0 H Small: all four match on both prefill paths.
- Kanana-2: three of five match on the default path (two diverge at reference
  margins of 0.38 and 1.16); DeepSeek-V2-Lite: four match, two exact ties, one
  diverges at a margin of 0.25.

For Kanana-2 and DeepSeek-V2-Lite the Q8_0 kernels were also checked against
the FP16 backend running the same quantized values written back as FP16. Over
a 43-token prompt, the dense first layer agreed to within 0.15%, and in the
first expert layer the tokens routed to the same experts agreed to within
0.33%. One or two tokens per prompt were routed to a different near-tied
expert, which changes that token's expert output by 4-8% and accounts for the
two runs choosing different tokens later. The same sensitivity explains why
these two models diverge from the FP16 oracle more readily than the dense ones.

### Q4_K_M quantized with moirae_quantize

Measured as for Q8_0 above (about 1.44K prompt tokens, warm, greedy).

| Engine | Weights FP16 / Q8_0 / Q4_K_M (GB) | Prefill (tok/s) | Decode FP16 / Q8_0 / Q4_K_M (tok/s) |
| --- | --- | --- | --- |
| Granite 4.2 8B | 17.6 / 9.3 / 5.3 | ~830 | ~26 / ~49.6 / ~59 |
| Granite 4.2 30B | 58.6 / 31.1 / 17.7 | ~290 | ~7.8 / ~16.3 / ~20.2 |
| Granite 4.0 H Small | 64.4 / 34.2 / 19.6 | ~895 | 20.3 / 26.8 / 32.5 |
| Kanana-2 30B | 61.3 / 32.8 / 18.9 | ~760 | 20.0 / 21.6 / 22.5 |
| DeepSeek-V2-Lite | 31.4 / 16.7 / 9.6 | ~1,650 | 32.8 / 36.1 / 40.0 |

Granite 4.2 prefill is slower than in FP16 and Q8_0 (about 1,100 and 380
tok/s), as the K-quant matrices are decoded before each matrix product. The
quantizer converts the 8B model in about 20 seconds.

A 4-bit model is a different model, so its greedy output leaves the FP16
oracle within a few to a few dozen tokens on most prompts; that is expected
and is not what was tested. The kernels were tested against the FP16 backend
running the same quantized values written back as FP16 (`--as-fp16`):

- Kanana-2 and DeepSeek-V2-Lite: on all 12 oracle prompts the Q4_K_M backend
  and that reference stopped matching the oracle at the same step with the
  same token. Per stage, the dense first layer agreed to within 0.16% and the
  first expert layer to within 0.18%, with every token routed to the same
  experts.
- Granite 4.0 H Small: identical outcomes on all four prompts for both prefill
  paths.
- Granite 4.2 8B: identical outcomes on four of five prompts; on the fifth the
  two left the oracle at different steps (10 and 13).

An independent decoder (the `gguf` Python package) reads the quantizer's
blocks back with a relative error of about 7% for Q4_K and 1.9% for Q6_K.

### Parallel argmax in the MoE and hybrid engines

DeepSeek-V2-Lite, Kanana-2 and Granite 4.0 H Small picked the greedy token
with one GPU thread scanning all the logits, about 5 ms per token. They now
use the threadgroup-wide argmax of the ternary engine (ties still go to the
lowest index). Decode at about 1.44K tokens of context, greedy, one run each;
the earlier tables in this file predate the change:

| Engine | FP16 before / after (tok/s) | Q4_K_M before / after (tok/s) |
| --- | --- | --- |
| DeepSeek-V2-Lite | 32.8 / 38.8 | 40.0 / 49.8 |
| Kanana-2 30B | 20.0 / 22.5 | 22.5 / 26.2 |
| Granite 4.0 H Small | 20.3 / 22.5 | 32.5 / 38.7 |

The FP16 oracle results are unchanged (7/7 with one exact tie, 5/5 and 4/4).
Builds with sampling enabled read the logits on the CPU and gain nothing.

### DeepSeek-R1-Distill-Llama-70B (dense, Q4_K_M)

The Granite 4.2 engine built for 80 layers and hidden size 8192. M5 Max,
128 GB, about 1.44K prompt tokens, greedy, 64 generated tokens.

| Weights | Size (GB) | Context | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Q4_K_M | 42.5 | 131,072 | ~98 first run, ~130 warm | ~8.5-9.3 |
| Q8_0 | 75.0 | 16,384 | ~110 first run, ~210 warm | ~7.1 |

Unlike the smaller Granite models, Q8_0 decodes slower than Q4_K_M here: at
75 GB it is limited by memory bandwidth (about 500 GB/s reported). Q8_0 does
not fit beside the 40 GB KV cache of the full context. FP16 (141 GB) does not
fit at all and was never run.

Against the Hugging Face FP16 reference on three short prompts, Q8_0 matched
two in full and the third up to a 0.125-logit near-tie; Q4_K_M matched 9, 5
and 19 tokens before near-ties.

### Qwen 2.5 72B (dense, Q4_K_M and Q8_0)

Same engine and method as the 70B above, 1,452 prompt tokens, 32K context,
two runs each.

| Weights | Size (GB) | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: | ---: |
| Q4_K_M | 44.0 | ~122-129 | ~7.1-8.2 |
| Q8_0 | 77.5 | ~143-157 | ~6.5 |

Against the Hugging Face FP16 reference on three short prompts, Q8_0 matched
all three in full; Q4_K_M matched two in full and 23 of 24 tokens on the
third. Before the MLP was padded to a whole number of K-quant blocks (see the
README), Q4_K_M produced one constant wrong token while Q8_0 was correct.

### Devstral 2 123B (dense, Q4_K_M)

Same engine, 64K context (22 GB of KV cache; 71.4 GiB of weights, 94.6 GiB in all). One run each on
an M5 Max, sampling at the model's temperature of 0.15.

| Prompt (tokens) | Prefill (tok/s) | Decode (tok/s) | Decode bandwidth |
| ---: | ---: | ---: | ---: |
| 408 | 29.7-38.3 (cold) | 5.1 | ~359 GB/s |
| 1,422 new, 1,872 in context | 67.9 | 4.5 | ~316 GB/s |

Decode is memory-bound at about 70 GB per token, as expected; the 408-token figure includes the
first run's page-in of the weights.

### FP16, Q8_0, and Q4_K_M comparison

On an Apple M5 Max, each precision used the same 954-token chat-formatted
prompt and a 32-token generation cap. Each backend had one warm-up followed by
five measured fresh-context trials; all measured trials generated 32 tokens.
The backend runs were sequential in FP16, Q8_0, Q4_K_M order. At this prompt
length, all three used Metal 4 MPP GEMM; FP16 used its default direct weight
reads, while Q8_0 and Q4_K_M staged weights. Tiled MPP attention was disabled.

| Precision | Prefill samples (tok/s; median) | Median TTFT (ms) | Decode samples (tok/s; median) |
| --- | --- | ---: | --- |
| FP16 | 545.95, 544.78, 540.00, 543.10, 537.07 (**543.10**) | 1,756.57 | 7.11, 7.15, 7.08, 6.79, 7.17 (**7.11**) |
| Q8_0 | 548.40, 526.78, 500.49, 484.75, 481.24 (**500.49**) | 1,906.13 | 8.91, 8.89, 8.85, 8.80, 8.75 (**8.85**) |
| Q4_K_M | 192.37, 192.39, 192.45, 192.34, 192.36 (**192.37**) | 4,959.07 | 10.46, 10.47, 10.46, 10.47, 10.47 (**10.47**) |

Q4_K_M prefill was about 2.8× slower than FP16 and 2.6× slower than Q8_0 in
this run, while its decode rate was the highest. Q8_0 prefill declined across
its sequential samples (548.40 to 481.24 tok/s); because precision runs were
not interleaved, thermal or GPU-clock drift may confound the FP16-versus-Q8_0
median comparison. The Q4_K_M measurements were comparatively stable. Treat
these as matched-workload results, not a fully paired precision comparison.

### Q8_0 weight-stationary MPP prefill

The experimental Q8_0 weight-stationary Metal 4 kernel uses a 128-token ×
32-output-column tile instead of the default staged 64 × 64 tile. With the
same 716-token prompt and a 32-token generation cap, one warm-up followed by
three interleaved fresh-context trials per variant measured:

| Q8_0 MPP tile | Prefill samples (tok/s; median) | Median TTFT (ms) | Decode samples (tok/s; median) |
| --- | --- | ---: | --- |
| Default staged 64×64 | 395.26, 394.04, 389.60 (**394.04**) | 1,817.09 | 9.14, 9.22, 9.20 (**9.20**) |
| Experimental weight-stationary 128×32 | 413.20, 436.82, 415.38 (**415.38**) | 1,723.74 | 9.24, 9.24, 9.21 (**9.24**) |

The experimental tile improved median prefill by 5.4% and reduced median TTFT
by 5.1%; decode was effectively unchanged. All trials produced identical token
histories. Enable it with `MOIRAE_QWEN_Q8_WEIGHT_STATIONARY=1`. Repeat under
controlled thermal conditions before treating the exact gain as stable.

### Q4_K_M MPP prefill

On an Apple M5 Max, one run per variant used the same 66-token chat-formatted
prompt and capped generation at 32 tokens. Q4_K_M mixes Q4_K and Q6_K tensors.
Its Metal 4 path stages dequantized 32-value weight tiles in FP16 before MPP
GEMM; Q8_0 uses its existing staged MPP path.

| Variant | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: |
| Q4_K_M, legacy GEMM | 46.76 | 5.45 |
| Q4_K_M, staged MPP | 72.81 | 5.45 |
| Q8_0, staged MPP | 103.66 | 10.55 |

The new Q4_K_M MPP path improved prefill by about 56% versus its legacy path;
decode was unchanged, as expected. It remains slower than Q8_0 in this sample
(about 1.42× for Q8_0 prefill and 1.94× for Q8_0 decode). These are
exploratory single-run results, not a stable ranking; the short comparison had
no repetitions or warm-up.

### Q4_K_M larger token tile

The 64-token × 64-output-column fallback tile stages each dequantized weight
tile for those token rows. The default 128-token × 32-output-column tile
reduces the number of prompt-row tiles from 15 to 8 for
this 954-token prompt. It does **not** make a weight tile resident for the
entire prompt; each tile is still staged again for the next token group. The
experimental tile uses 18 KiB of threadgroup memory, within the M5 Max's limit.
This describes kernel-level staging; physical DRAM transactions were not
measured, so device-cache hits may already avoid some repeated DRAM reads.
Because the output tile also changes from 64 to 32 columns, this tests a
different tile shape as well as greater token reuse.

One warm-up and five fresh-context trials per variant, with the same 954-token
prompt and 32-token generation cap, measured:

| Q4_K_M MPP tile | Prefill samples (tok/s; median) | Median TTFT (ms) | Decode samples (tok/s; median) |
| --- | --- | ---: | --- |
| Default 64×64 | 193.27, 192.39, 192.53, 186.91, 187.06 (**192.39**) | 4,958.64 | 10.47, 10.47, 10.39, 10.28, 10.35 (**10.39**) |
| Experimental 128×32 | 326.75, 325.87, 312.01, 301.77, 300.00 (**312.01**) | 3,057.63 | 10.48, 10.47, 10.46, 10.43, 10.42 (**10.46**) |

The 128×32 median was 62% higher for prefill, with no meaningful decode
change. A separate same-prompt A/B smoke run produced identical 32-token
sequences. Both five-run groups declined over time, and the variants were run
in blocks rather than interleaved, so repeat under controlled thermal
conditions before treating the exact gain as stable. Set
`MOIRAE_QWEN_Q4_WEIGHT_STATIONARY=0` to use the 64×64 fallback.

#### Weight-first iteration strategy

For a dense layer, prefill computes `Y[M,N] = X[M,K] × W[N,K]^T`. A
token-first loop handles each prompt token through the weight matrix before
moving to the next, exposing little explicit cross-token reuse. A weight-first
tile instead loads and dequantizes one `K_TILE × OUTPUT_TILE` weight block,
then applies it to several token rows before moving on. This can reduce
repeated Q4 unpacking and threadgroup staging while keeping the same matrix
multiplication.

The Q4_K_M kernel implements this reuse within each threadgroup. Its default
tile covers 64 tokens × 64 output columns, with K processed in chunks of 32:
each decoded FP16 weight tile is reused across those 64 token rows. The
experimental 128 × 32 tile raises reuse to 128 token rows while narrowing the
output tile. Threadgroups for different prompt tiles cannot share threadgroup
memory, so the same weights are decoded and staged again for the next token
tile; GPU cache behavior may reduce actual device-memory traffic.

The tile dimensions trade reuse against scratch space and parallelism. The
default needs about 20 KiB for its FP32 output tile and FP16 weight tile; the
128 × 32 variant needs about 18 KiB. A 128 × 64 shape would need about 36 KiB,
exceeding the M5 Max's 32 KiB threadgroup-memory limit. Processing the whole
prompt with one resident weight tile would also reduce independent
threadgroups or require more accumulation storage. The 128 × 32 benchmark
above is therefore a reuse-versus-tiling experiment, not evidence that each
weight is fetched from DRAM exactly once.

### Tiled MPP attention

An opt-in Metal 4 attention kernel uses MPP for tiled QKᵀ and PV products with
online softmax and causal masking. On the M5 Max, interleaved baseline and
experimental runs on the same 860-token prompt with generation capped at 32
tokens gave these medians after one warm-up and five measured runs per variant:

| Attention path | Prefill (tok/s) | TTFT (ms) | Decode (tok/s) |
| --- | ---: | ---: | ---: |
| Existing SIMD GQA | 183.97 | 4,675 | 10.67 |
| Tiled MPP | 186.37 | 4,614 | 10.64 |

The measured prefill gain was about 1.3%, small enough to be within run
variation. Generated text matched for the checked runs. The other dense engines
retain the opt-in `MOIRAE_QWEN_MPP_ATTENTION=1` path for this reason.

Granite 4.2 is now measured on its own profile rather than using the older
generic result. On a 1,448-token Granite 30B Q4_K_M prompt, three alternating
fresh-backend trials after one warm-up gave a 310.23 tok/s median for the
legacy attention path and 345.40 tok/s for tiled MPP (+11.3%). Median TTFT fell
from 4,667.5 ms to 4,192.3 ms. Granite therefore selects MPP attention by
default on a supporting Metal 4 device; `MOIRAE_QWEN_MPP_ATTENTION=0` restores
the legacy path. Both paths matched the pre-change token streams on all five
installed Granite 30B oracle cases.

### Q4_K_M decode GEMV

After specializing Q4_K/Q6_K decode GEMV to process packed groups together
and use vector dot products, a fresh-context 62-token prompt with generation
capped at 32 tokens measured **12.78 tok/s**. The earlier 66-token run measured
**5.45 tok/s** before this optimization. A repeat in the same backend continued
the existing context and measured 12.49 tok/s, so it is not an independent
fresh-context sample. The result is promising, but the differing prompt lengths
and limited fresh-context samples make the apparent 2.35× gain exploratory.

### FP16 MPP direct weight reads

The FP16 MPP GEMM path now reads weights directly from device memory instead of
copying each weight tile into threadgroup memory. On the same 418-token prompt,
three runs per variant produced:

| Variant | Prefill throughput (tok/s) | Median |
| --- | ---: | ---: |
| Staged FP16 weights | 102.29, 207.24, 205.88 | 205.88 |
| Direct device reads | 306.78, 304.73, 306.36 | 306.36 |

Direct reads were **1.49× the median throughput** (+48.8%), reducing median
prefill time from about 2.03 s to 1.36 s (about 32.8%). The first staged run
was a slow outlier; the other two staged runs were consistent. Variants
alternated, each sample used a fresh backend process, and there was no separate
warm-up. The cause of the outlier was not isolated, so repeat under controlled
thermal conditions before treating the exact gain as a stable benchmark. A
final run with direct reads enabled by default measured 298.16 tok/s.

One full generation per variant produced matching text and 272 tokens. Decode
was essentially unchanged at 7.30 tok/s staged and 7.29 tok/s direct; a later
direct-default smoke run measured 7.10 tok/s. This is too little data to claim
a decode difference.

On Metal 4 devices, FP16 batches of at least 64 tokens now use direct reads by
default. Set `MOIRAE_QWEN_METAL4_STAGE_WEIGHTS=1` to select the staged variant,
or `MOIRAE_QWEN_DISABLE_METAL4=1` to force the legacy GEMM path. Q8_0 remains
staged because its block weights must be dequantized.

### Metal 4 MPP GEMM versus legacy GEMM

On a 269-token prompt, previous median measurements showed approximate prefill
throughput improvements from MPP GEMM over the legacy SIMD-group path:

| Precision | Approximate prefill improvement |
| --- | ---: |
| FP16 | +24% |
| Q8_0 | +134% |

Decode was essentially unchanged. These were separate-run measurements, not a
fully paired benchmark. MPP is selected for batches of at least 64 tokens when
the Metal 4 library is available.

### GQA attention changes

The batched and decode GQA kernels were changed to use one 32-thread SIMD group
per head, with each lane handling four dimensions. This removed shared-memory
reductions and per-key threadgroup barriers, but the key traversal remains
serial.

On a 269-token prompt, three-run medians versus the prior MPP baseline were:

| Precision | Prefill before → after | Decode before → after |
| --- | ---: | ---: |
| FP16 | 147 → 153 tok/s (+4%) | 7.15 → 7.36 tok/s (+3%) |
| Q8_0 | 256 → 266 tok/s (+4%) | 9.47 → 10.11 tok/s (+7%) |

These were separate-run comparisons, so the modest gains are indicative.

Granite's decode value pass was then changed from one SIMD group per query
head to one SIMD group per KV head. The group reads each V-cache value vector
once and updates all four Granite query heads that share it. On the 30B
Q4_K_M 512K profile, otherwise identical runs measured:

| Active context | Decode before | Decode after | Change |
| ---: | ---: | ---: | ---: |
| 1,448 | 19.70 tok/s | 20.30 tok/s | +3% |
| 31,621 | 7.20 tok/s | 9.64 tok/s | +34% |
| 63,213 | 3.98 tok/s | 5.16 tok/s | +30% |

The output was identical to the pre-change baseline for all five installed
Granite 30B oracles. The gain grows with context because the optimized path
removes three redundant reads of every V-cache entry per KV head.

### Tile-size experiment

Repeated tests showed that widening the legacy prefill tile from 32×32 to
32×64 was slower. The 32×32 baseline and 32×64 experiment measured:

| Precision | 32×32 | 32×64 |
| --- | ---: | ---: |
| Q8_0 | 52.94 tok/s | 44.03 tok/s |
| FP16 | 36.47 tok/s | 33.27 tok/s |

The wider dispatch was removed; the 32×32 path remains the legacy fallback.

## Lessons

- **Prioritize prefill tensor work.** MPP GEMM has produced the largest measured
  gains so far, particularly for Q8_0.
- **Avoid assuming bigger tiles are faster.** The 32×64 experiment lost to
  32×32 on both precisions.
- **Remove synchronization carefully.** The SIMD-group GQA change improved
  results modestly, but serial key traversal is still a structural limitation.
- **Separate prefill and decode.** Decode remains largely memory-bandwidth
  bound; tensor-core GEMM changes that help large batches do not necessarily
  improve single-token generation.
- **Read a prefill bandwidth score as throughput, not occupancy.** Prefill
  is bound by multiply-adds: at 83% on the reference metric the Muse path
  moves 42% of what the bus can carry, and the ceiling is the 50 to 60
  TFLOP/s of the FP16 products.
- **Narrower operands buy speed with fidelity, not for free.** INT8
  activations on INT4 weights multiply at 100 TFLOP/s and prefill Muse 1.5
  to 1.7 times as fast, but move the logits twelve to sixteen times as far as the
  8-bit K/V cache does and make the output depend on whether a history was
  decoded or replayed.
- **Keep the steps of a sum where the positions are, not where the memory
  is.** A tensor product in two runs equals one only if the runs end at
  multiples of 16 terms. Muse's first tensor attention cut its steps at a
  chunk's first row and gave a prompt different bits when turns cut it
  differently, which INT8 activations turned into different choices at one
  position in sixteen. Steps on a fixed grid of positions, with the one cut
  step gathered, cost nothing measurable on a long prompt.
- **Hold a lossy profile to its own noise.** One W4A8 divergence in three
  exceeds a near-tie limit set for FP16 activations, for no reason but its
  rounding; a test that fails by chance teaches nothing.
- **Time standalone kernels back to back.** A GPU left idle for a fraction
  of a second slows down, and a kernel timed after a pause reads 15 to 80%
  long, the short ones most.
- **Precision rankings are phase-dependent.** In the 954-token comparison,
  Q4_K_M prefill was about 2.8× slower than FP16, but decode was about 1.5×
  faster. Compare both phases when choosing a format; Q8_0's prefill ranking
  remains uncertain because its sequential samples declined during the run.
- **Benchmark with repeated, matched runs.** Warm up first, alternate variants,
  repeat at least five times, control generated-token counts, and report
  medians plus prompt and generation lengths. Avoid interpreting a single
  result or a separate-run comparison as a reliable speedup.

## External benchmark context

- **llama.cpp:** its Metal 4 tensor-API work reported M5 Max LLaMA 2 7B
  PP512 improvements of 62% for Q8_0 and 95% for FP16, with decode nearly
  unchanged. This is a different model and workload, not a direct comparison
  with Moirae. See [llama.cpp PR #20962](https://github.com/ggml-org/llama.cpp/pull/20962).
- **BaseRT:** its M5 paper reports up to 3.9× MLX and 6.4× llama.cpp prefill
  throughput, using MPP GEMM and tiled FlashAttention-style QKᵀ/PV products.
  Its M5 Pro evaluation uses prompt lengths of 128–2,048 tokens, 128 generated
  tokens, and five repetitions. It reports decode as memory-bound and uses
  specialized decode kernels. The paper tests M5 Pro, not M5 Max, so its
  speedups should not be projected onto this machine. Its public engine
  implementation is proprietary; these details come from the paper. See
  [the paper](https://arxiv.org/abs/2607.19438).
- **MLX quantized matmul:** experimental NAX/int8 results report roughly
  1.18–1.20× gains on M5 Max for sufficiently large batches, but its affine
  quantization and group-size assumptions differ from Moirae's symmetric
  Q8_0 blocks. This is a research lead, not a directly transferable result.
- **Meta muse-inference:** Meta's chart for Muse Glimmer 1.5 on an M5 Max
  shows 1.3K and 1.2K tok/s of prefill at 8K and 32K input tokens, against
  829 and 638 tok/s for Moirae's KIVI profile. Its Metal checkpoint
  multiplies INT8 activations by INT4 weights, which the model was distilled
  for, fuses projections and keeps a BF16 K/V cache; Moirae serves the same
  weights with FP16 activations and an 8-bit cache. Meta's engine was not run
  here. Moirae's W4A8 build, which takes the same arithmetic into the Muse
  backend, reaches 1.43K and 1.24K tok/s with the tensor prompt attention
  (1.23K and 0.91K before it), and 1.28K on a warm 512-token turn against
  Meta's 1.5K. See
  [Prefill ceiling](#prefill-ceiling-multiply-adds-not-the-memory-bus),
  [W4A8](#muse-glimmer-15-w4a8-int8-activations-on-the-int4-weights) and
  [the prompt attention](#muse-glimmer-15-prompt-attention-on-the-metal-4-tensor-products).

## Optimization priorities

1. **Tune Granite MPP attention by prompt shape.** The default now wins on the
   measured Granite 30B prompt, but thresholds and tile dimensions should be
   checked at 64, 128, 256, 512, 1,024 and 2,048 tokens.
2. **Tune by prompt size and precision.** Benchmark MPP thresholds, tile sizes,
   and direct-versus-staged operands at several prompt lengths (for example
   128, 256, 512, 1,024, and 2,048 tokens). Keep the legacy path for shapes or
   devices where it wins.
3. **Keep decode bandwidth-focused.** Investigate weight/KV-cache traffic and
   fusion for the single-token path. Shared GQA V reads help, but Q8/Q4 K/V
   cache quantization is now the larger remaining long-context opportunity.
4. **Treat Q8_0 separately.** Its per-block scales and dequantization mean the
   FP16 direct-read result does not imply the same gain. Measure Q8_0-specific
   MPP layouts and fused dequantization before changing its current path.

## Current build and runtime paths

- FP16 and Q8_0 are separate binaries under
  `build/qwen2.5/32b/{fp16,q8_0}/qwen_backend`; Q4_K_M is under
  `build/qwen2.5/32b/q4_k_m/qwen_backend`.
- Metal 4 MPP GEMM is used for prefill batches `M >= 64` when supported.
- `MOIRAE_QWEN_DISABLE_METAL4=1` forces the legacy SIMD-group GEMM path.
- `MOIRAE_QWEN_METAL4_STAGE_WEIGHTS=1` selects staged FP16 MPP weights instead
  of the direct-read default. Q8_0 continues to stage dequantized weights.
- Q4_K and Q4_K_M use the 128×32 weight-stationary Metal 4 tile for prefill
  batches `M >= 64`; smaller batches and unsupported devices use legacy
  SIMD-group GEMM.
- Muse prefill uses 4,096-token chunks by default; set
  `MOIRAE_MUSE_PREFILL_CHUNK=2048` to restore the former boundary.
- Muse prompts of nine tokens or more attend on the Metal 4 tensor products
  in the layers whose cache is FP16. `MOIRAE_MUSE_FLASH=simd` selects the
  SIMD-group kernel, which also serves where Metal 4 is missing. The KIVI
  profile's FP16 layers keep the SIMD-group kernel unless
  `MOIRAE_MUSE_FLASH=tensor` is set.
- The Muse W4A8 build takes every prompt of two tokens or more through the
  INT8 × INT4 tensor product, in 128×32 tiles, and has no legacy path: it
  stops where Metal 4 is missing or `MOIRAE_QWEN_DISABLE_METAL4=1` is set.
- For `M >= 256`, Q4_K and Q4_K_M decode a matrix once into private FP16
  scratch and use the direct-read MPP product. Muse Q4_K uses the 128×32
  direct tile by default; `MOIRAE_QWEN_F16_PREFILL_TILE=64x64` selects the
  previous tile, while `MOIRAE_QWEN_Q4_PREDECODE=0`
  disables this phase-only path.
- Q4_K and Q4_K_M use the 128×32 MPP tile by default; set
  `MOIRAE_QWEN_Q4_WEIGHT_STATIONARY=0` for the 64×64 fallback.
- Granite 4.2 uses tiled MPP attention by default when Metal 4 supports it and
  `M >= 64`; `MOIRAE_QWEN_MPP_ATTENTION=0` selects the legacy path. The other
  dense engines opt in with `MOIRAE_QWEN_MPP_ATTENTION=1`.
- Backends accept `--shutdown-on-eos` or `--shutdown-on-complete` for
  benchmark automation.
  `MOIRAE_QWEN_MAX_GEN_TOKENS` sets the controlled decode ceiling (default
  8192); the effective limit is also at most 75% of remaining context/history
  headroom.

## Kernel source reorganization benchmark

After splitting shared attention and precision-specific GEMM sources, all
three reorganized backends completed inference. On the M5 Max, each run used
the default Metal 4 path, a 954-token prompt, and a 32-token generation cap.
Each precision had one warm-up and five fresh-backend trials, interleaved by
round. The prompt was a repeated coastal-city planning prompt; it matched the
earlier benchmark's token count, but not its exact text. It repeated this
paragraph 18 times, then appended the instruction below; the input frontend
added the Qwen ChatML wrapper:

> A coastal city is preparing for stronger storms and rising seas. Its leaders
> must balance flood defenses, emergency planning, housing, public budgets, and
> the needs of vulnerable residents. Explain practical trade-offs, uncertainty,
> and measures that can be adjusted over time.
>
> Provide a detailed synthesis with practical recommendations. Focus on warning
> systems, evacuation routes, resilient power, drainage, insurance, land-use
> rules, shelters, public communication, budgets fairly.

| Precision | Prefill samples (tok/s; median) | Median TTFT (ms) | Median decode (tok/s) |
| --- | --- | ---: | ---: |
| FP16 | 164.47, 126.07, 380.56, 225.79, 194.23 (**194.23**) | 4,911.63 | 7.16 |
| Q8_0 | 165.66, 421.23, 145.63, 399.17, 362.45 (**362.45**) | 2,632.08 | 8.83 |
| Q4_K_M | 134.31, 182.91, 183.51, 133.20, 185.36 (**182.91**) | 5,215.56 | 10.45 |

Q4_K_M prefill was within about 5% of the earlier 192.37 tok/s reference,
and decode was essentially unchanged. FP16 and Q8_0 varied widely between
trials, so their medians do not establish performance parity. Because the
prompt text differed from the earlier test and the FP16/Q8_0 results were
unstable, treat this as a runtime smoke benchmark rather than a conclusive
before/after comparison.

### Qwen3.8 vision tower (27 blocks, 1,152 wide, FP16 on Apple M5 Max)

The tower (`engines/qwen3.5/backend/qwen3_5_vision.c`) turns an image's patches (four to a token the model sees)
into features; `tests/test_qwen3_5_vision.c` times a second pass after a warm-up. The 2.7 TFLOP of matrix products
run in about 0.27 s at 4,096 patches (a 64 x 64 grid). The rest is attention within the image, which grows with
the square of the patch count:

| Patches (tokens) | Scalar attention | Matrix-unit attention |
| --- | ---: | ---: |
| 1,024 (256) | 153 ms | 79 ms |
| 4,096 (1,024) | 2,048 ms | 431 ms |
| 9,216 (2,304) | 9,386 ms | 1,436 ms |

The matrix-unit kernel (`v_attention_72`) sends the scores through threadgroup memory instead of reading the 8 x 8
matrices' elements from registers (`thread_elements`), which was several times slower in a first version of it.
Its output matches the NumPy reference, and so Hugging Face, to the tolerance of the FP16 activations
(`make test_qwen3_5_vision`). The default limit of 1,310,720 pixels is 5,120 patches.

### Qwen3.8 prefill over a long prompt (flash attention)

`q35_attention` gave each (token, query head) one threadgroup that walked the cache with scalar code, which made
the 16 full-attention layers cost O(n^2) at under 1 TFLOP/s: a 27K-token prompt spent about 184 s of its 279 s there.
`q35_attention_flash_<head size>` computes causal attention for a batch of tokens on the matrix units (see its
comment in `engines/qwen3.5/kernels/qwen3_5.metal`): 32 queries of a head to a threadgroup, keys and values in tiles of
16 through threadgroup memory, an online softmax whose scores go through a small threadgroup buffer. Standalone
(`q35_attention_flash_256`, 24 heads on 4 key-value heads, 4,096 tokens, 2.1 TFLOP causal) it took:

| Variant | Time | TFLOP/s |
| --- | ---: | ---: |
| All 256 output dimensions in one threadgroup | 118 ms | 1.7 |
| Rows of the tiles padded by 8 halves | 118 ms | 1.7 |
| Two halves of the output dimensions to two threadgroups (kept) | 32 ms | 6.4 |
| Four quarters | 54 ms | 3.8 |

With all 256 dimensions the 32 accumulator matrices are 64 registers a lane and the kernel runs at a seventh of the
speed of the 64-wide head (12 TFLOP/s). Splitting the output dimensions makes each threadgroup form all of S but
accumulate half of P V. Qwen3.8-27B Q4_K_M, greedy, one prompt of the given length (Apple M5 Max):

| Prompt | Before | After |
| --- | ---: | ---: |
| 3,402 tokens | 11.8 s (287 tok/s) | 9.3 s (367 tok/s) |
| 10,202 tokens | about 61 s (estimated: 35.7 s without attention plus the measured scaling) | 30.3 s (337 tok/s) |
| 27,182 tokens | 279 s (97 tok/s) | 97 s (280 tok/s) |

What is left at 3.4K tokens (9.2 s), found by skipping one kernel kind at a time: the weight matrix products about 7.5 s
(about 24 TFLOP/s through the Metal 4 path), the Gated DeltaNet recurrence `q35_delta_rule` 1.2 s (one threadgroup of 128
threads for each of 48 value heads, three reductions a token, the state in device memory), the convolution 0.2 s,
the attention itself about 0.4 s (computed from the kernel's throughput, not timed).

The recurrence was then rewritten (the same inputs and outputs, three kernels instead of `q35_delta_rule`):
`q35_delta_normalize` normalizes q and k for every token and head at once, `q35_delta_scan_<k_dim / 8>` runs the recurrence
with two threads to each column of the state, which they keep in registers for all the tokens (a shuffle adds their
partial sums, and the state is read and written once per call), and `q35_delta_output` applies the gated RMSNorm to every
token and head at once. Nothing in the scan waits on a reduction or a barrier any more. Skipping one kernel kind at a time
at 3,402 tokens again: the scan 0.6 s (it was 1.2 s with the normalizations in it), the other two and the convolution
too little to measure. Prefill of 3,402 tokens: 9.3 s to 8.8 s (367 to 387 tok/s); 10,202 tokens: 30.3 s to 29.8 s. Decoding
is unchanged within noise (19.7 tok/s after 3.4K tokens). What is left of the scan is latency, about 3.5 us a token for
each of 48 layers: its loads of the token's q, k, v and gates are not issued before the previous token's arithmetic ends.


`q35_attention` gives each (token, query head) one threadgroup that walks the whole cache, so a decoded token keeps
24 threadgroups busy and the six query heads of a key-value head each read its keys and values. For up to 8 tokens
over a cache of at least 32 positions the engine now runs `q35_attention_split_<G>_<PL>` instead: a threadgroup takes
one range of the cache (16 positions at least, 64 ranges at most) of one key-value head, serves all six of its query
heads from one read, and writes an unnormalized partial result; `q35_attention_merge` combines the ranges and applies
the gate. Q4_K_M, greedy, 48 generated tokens after a prompt of the given length (Apple M5 Max):

| Prompt | One threadgroup per head | Split-K, 4 key-value heads x 64 ranges |
| --- | ---: | ---: |
| 3,402 tokens | 13.6 tok/s | 20.1 tok/s |
| 27,182 tokens | 7.5 tok/s | 14.3 tok/s |

Decoding with almost no context runs at about 21 tok/s (47 ms a token), so attention still costs about 23 ms a token at
27K tokens (it was 86 ms). The ranges sweep (32 to 128 ranges, 16 to 256 positions each) is flat at 27K tokens;
grouping the query heads helped there and hurt at 3.4K until there were enough ranges to fill the GPU.

### Q4_K_M prefill: dequantize once, multiply in FP16

`qwen_gemm_q4_k_m_batched_metal4_weight_stationary` decodes every weight element again for each tile of 128 tokens
(block address, scale and minimum, float conversions): about a third of the 7.5 s of matrix products at 3.4K tokens
(the FP16 weights ran at about 36 TFLOP/s, Q4_K_M at about 24). For batches of at least 256 tokens
`metal_dispatch_gemm_batched` now runs `qwen_dequant_q4_k_m_f16` (one thread per group of 32 values, scale and minimum
fetched once, the values the per-element decoder gives bit for bit) into a private FP16 scratch buffer of the matrix's
size (178 MB for the largest, grown on demand) and then the FP16 direct-read kernel `qwen_gemm_batched_metal4_f16_direct`.
The extra traffic is a write and a read of the matrix per chunk, about 0.1 s a 2,048-token chunk against 4.5 s of products.
`MOIRAE_QWEN_Q4_PREDECODE=<tokens>` sets the smallest batch (default 256) and `0` turns it off. Q4_K_M, greedy, one
prompt of the given length (Apple M5 Max); greedy output after a 2K-token prompt is identical with and without it:

| Prompt | Weight-stationary | Predecoded |
| --- | ---: | ---: |
| 3,402 tokens | 8.8 s (387 tok/s) | 5.7 s (595 tok/s) |
| 10,202 tokens | 29.8 s (342 tok/s) | 21.8 s (469 tok/s) |
| 27,182 tokens | 97 s (280 tok/s) | 75 s (363 tok/s) |

That is faster than the FP16 weights (530 tok/s at 3.4K), which I have not explained: the scratch is hot in the cache
after its write, where the FP16 weights are read from memory.
The same kernels and dispatch are in the Qwen2.5 and DeepSeek-R1-Distill-Qwen-32B engines, whose bridges are separate
copies. Their prefill of 3,602 tokens (Q4_K_M, greedy, 32 generated tokens identical with and without it, oracles unchanged):
Qwen2.5-32B 16.9 s to 14.6 s (213 to 247 tok/s), DeepSeek-R1-Distill-Qwen-32B 18.6 s to 15.8 s (194 to 229 tok/s).
The gain is smaller than on Qwen3.8; I did not profile where the rest of their prefill goes.

### Qwen3.8 prefill: what is left (Q4_K_M, predecoded)

Skipping one kind of kernel at a time (a temporary hook in `metal_dispatch_custom`, not kept):

| Prompt | Total | Delta scan | Flash attention | Convolution | All `q35_*` kernels |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3,402 tokens | 5.9 s | 0.4 s | 0.1 s | below noise | 1.2 s |
| 27,182 tokens | 72.6 s | not resolved (noise of several seconds) | 19.2 s | | |

The rest of the 3.4K prefill, 4.7 s, is the weight matrix products and the norms: 27 B parameters x 2 x 3,402 tokens
is 184 TFLOP, so about 39 TFLOP/s. At 27K tokens attention is the one large item left (26% of the time, about 7.6 TFLOP/s
of useful work), and four attempts to speed up `q35_attention_flash_256` did not help, measured standalone at 4,096 tokens
(24 heads, 2.1 TFLOP causal; the kernel as it is takes 34 ms, 6.0 TFLOP/s):

| Change | Time |
| --- | ---: |
| Tiles of 8 keys / 32 keys | 33 ms / 38 ms |
| 2 or 1 SIMD groups to a threadgroup (grid adjusted) | 43 ms / 86 ms; 8 does not compile |
| Next tile read into registers during the products, two tile buffers, one barrier a tile | 39 ms |
| S = Q K^T split into 2 / 4 / 8 independent chains of products (added by the identity) | 35 ms / 119 ms / 190 ms (registers spill) |

Taking the products out of the kernel one at a time changes nothing (S alone, P V alone: 34 ms), and taking both out
leaves 8.8 ms, with the global loads alone 7 ms, so the products are not simply throughput- or latency-bound; what
limits them is probably the 64 + 32 registers of query fragments and accumulators. A different structure (the Metal 4
tensor operations for S and P V, or sharing S between the two halves of the output dimensions) is the next thing to try;
the most it can save is about 10 s of 73 at 27K tokens and nothing at 3.4K. The delta scan, at 0.4 s of 5.9 s, is not
worth the work.

### Qwen3.8 decode: where a token's time goes (Q4_K_M, 512K YaRN profile)

A decoded token reads 15.5 GB of quantized weights (12.1 GB Q4_K and 3.4 GB Q6_K; the embedding table is not read)
and 0.2 GB of FP16 weights and recurrent state, 15.7 GB in all, so on this Mac (40-core GPU, 614 GB/s rated) 75% of
the memory bandwidth is 29.3 tok/s, 34.1 ms a token. `qwen3.8-27b-512k`, default sampling (temperature 1, top-k 20,
top-p 0.95), 64 tokens after a 65-token prompt, three runs each in turn with the Mac idle between them, and one run
each after a 26,455-token prompt:

| Context | Before | After |
| --- | ---: | ---: |
| 65 tokens | 16.4 tok/s (61.1 ms), 257 GB/s, 42% | 26.4 tok/s (37.9 ms), 414 GB/s, 67% |
| 26,455 tokens | 14.7 tok/s (68.3 ms) | 20.3 tok/s (49.3 ms) |

Three changes, measured one after another with a fixed seed (60.4, 47.0, 40.2 and 37.9 ms a token):

- **The sampler** sorted every token within 30 nats of the best one (most of the 248,320) to keep 20: 13 ms a token on
  the CPU. It now keeps the `top_k` best in order as it reads the logits; the tokens drawn are the same.
- **`qwen_gemv_q4_k_m`** picked each lane's two 6-bit scales and minimums out of the block's 12 packed bytes with a
  variable index. A lane's groups never change, so it now reads them with three 16-bit loads at fixed offsets. The 417
  products of a token, run alone over the real weights: 38.6 ms to 30.8 ms; Q4_K matrices 375 to 500 GB/s (Q6_K ones
  are at 527 GB/s, and a kernel that only does the Q4_K loads reaches 504). The results are bit for bit the same.
  (Those two figures are a prototype's. The kernel as it was committed measured 32.1 ms and 472 GB/s: see the next
  section.)
  Taking the scale and minimum out of the per-weight arithmetic, or sharing a load of the activations between two or
  four rows, changed nothing (3% at most), so they were not kept.
- **`q35_dense_f16`** (the decay and update-strength projections, 96 small FP16 products a token) took 3.0 ms a token
  with one value to a load, 160 steps a lane; four values to a load take 0.8 ms. This one adds the products in another
  order, so a sampled reply is not that of an earlier build with the same seed; the seven Hugging Face oracles still
  match token for token.

What is left of the 37.9 ms, found by skipping one kind of kernel at a time: the weight products 32.3 ms, the RMSNorms
2.1 ms (129 dispatches of one 256-thread threadgroup), the other `q35_*` kernels about 3.3 ms. Nothing is spent outside
the kernels: a token with every dispatch skipped takes 0.01 ms, and 1,251 memory barriers and 834 small dispatches added
between the products cost under 1 ms. Reaching 75% therefore needs most of those 5.4 ms removed, or faster products.

With a long context the cache is most of what a token reads (64 KiB a position: 34.4 GB at 512K positions), and
`q35_attention_split_6_8` reads it at well under half the rated bandwidth. One token over 16 layers of a random cache,
the kernel alone:

| Positions | Attention (ms a token) | Cache read |
| ---: | ---: | ---: |
| 27,182 | 7.5 | 238 GB/s |
| 131,072 | 33.7 | 255 GB/s |
| 262,144 | 66.7 | 258 GB/s |
| 524,288 | 132.7 | 259 GB/s |

From 16 to 512 ranges it stays between 241 and 281 GB/s, so it is not short of threads; each position costs every
query head a reduction over the SIMD group, two exponentials and a rescaling of its accumulator. In the engine it took
8.4 ms a token at 26,455 positions. A full 512K context would then decode at about 5.9 tok/s (not measured), and 75%
there, 9.2 tok/s, needs the kernel to read about 470 GB/s.

These figures move with the Mac's temperature: straight after 80 s of prefill a short prompt decoded at 48.9 ms a token
where it takes 37.9 ms cold, and at 41.4 ms after a minute idle (on AC power, the automatic energy mode).

### Qwen3.8 decode: the rest of the way to 75% (Q4_K_M, 512K YaRN profile)

The same profile and method as above, from the 26.4 tok/s it ended at. Default sampling, three runs each in turn at
the first two lengths (64 and 32 tokens generated), one run each at the third:

| Context | Before | After |
| --- | ---: | ---: |
| 65 tokens | 26.4 tok/s (37.9 ms), 414 GB/s, 67% | 29.9 tok/s (33.4 ms), 470 GB/s, 77% |
| 1,485 tokens | 25.1 tok/s (39.9 ms) | 28.2 tok/s (35.5 ms), 445 GB/s, 72% |
| 26,455 tokens | 20.0 tok/s (50.1 ms) | 22.9 tok/s (43.7 ms), 398 GB/s, 65% |

So the short-context figure is past 75% of the rated 614 GB/s, and the others are not: what they lack is the
attention over the cache (the table of `q35_attention_split_6_8` above), which these changes do not touch.

A greedy build spent its 37.5 ms a token like this (skipping one kind of kernel at a time, 96 tokens, three runs in
turn): the weight products 32.9 ms, the RMSNorms 2.2 ms, the two FP16 projections 1.1 ms, the attention over 65 to 160
positions 0.4 ms, `q35_delta_normalize` 0.3 ms, the convolution, scan and output about 0.3 ms together, `q35_attn_prep`
and the argmax 0.14 ms each, SwiGLU 0.07 ms. The GPU was busy for 37.07 ms of the 37.25 ms between commit and
completion, and encoding a token's 950 dispatches took the CPU 0.26 ms, so encoding the next token ahead of time is
not worth building.

Two things did not help and say how the GPU runs these: issuing the two small projections before the two large
products of their stage changed nothing (0.02 ms), and giving the existing norm kernel 1,024 threads in place of 256
saved 1.0 ms. Dispatches run one after another, and a small kernel costs what its longest thread does, about 10 ns an
operation; the cure is fewer steps a thread, on more threads.

| Change (greedy build, alone and together) | ms a token |
| --- | ---: |
| As it was | 37.48 |
| `qwen_gemv_q4_k_m`: a lane on 16 weights, a SIMD group on two blocks a step | 35.83 |
| `q35_add_norm`: one threadgroup of 1,024 threads, 5 values each, kept in registers | 36.01 |
| `q35_dense_pair_f16`: both projections in one dispatch, ten SIMD groups to a product | 36.44 |
| All three | 33.33 |

- **The product.** Timed alone over the real weights, the kernel of the last section read Q4_K at 472 GB/s (32.1 ms for
  a token's 417 products), not the 500 GB/s of its prototype; the same arithmetic in another shape of code. With eight
  packed bytes to a lane it reads 515 GB/s (30.0 ms), as much as the Q6_K path (513 to 527 GB/s). Kernels that only
  load, with the same dispatch, reach 504 GB/s at 4 bytes a lane and 511 GB/s at 8, so about 85% of the rating is what
  this pattern of loads gets. A lane's sum now runs over other weights than before, so results differ in the last
  bit of a half.
- **The norm** adds the residual and normalizes one token: 16 us a call to 6 us, 129 calls a token. The dense engine's
  kernel is unchanged; only this engine's decode uses the new one.
- **The projections** take 1 us a layer instead of 22 us. A batch gains nothing from the kernel (a 5,555-token prefill
  ran at 537 to 558 tok/s with it, a disturbed third run aside, and 549 to 571 without), so prefill keeps
  `q35_dense_f16`.
- **The argmax.** A sampling build draws from the logits on the CPU and never read the GPU's argmax; leaving it out
  takes 33.7 ms to 33.4 ms. One pass over the logits in the sampler in place of two changed nothing and was not kept.

Greedy output is the same token for token as before on four prompts (128 tokens each, one of them after 1,485 tokens),
the seven Hugging Face oracles match, and the kernels are checked against NumPy. A sampled reply is again not always
that of the previous build with the same seed (one of two prompts tried was, one was not).

Of the 33.4 ms a token now, the products are about 31 ms, which is near what their loads allow, so little is left
at short context. Other work on the Mac shows in these figures: with OneDrive and Spotlight indexing (a load average
of 8) the same runs took 37 to 52 ms a token.

### Qwen3.8 decode attention over a long cache (Q4_K_M, 512K YaRN profile)

With a long context the cache is most of what a token reads, and `q35_attention_split_6_8` read it at 258 GB/s
however many ranges it was given (the table two sections up): it kept an online softmax in every lane for every
position, which for each of the six query heads of a key-value head is a reduction over the SIMD group, two
exponentials and the rescaling of eight accumulators. The kernel now walks its range in tiles of 256 positions, in
three phases a tile: the scores, with a SIMD group to a position, a lane to 8 dimensions and the six queries in
registers; then each head's running maximum and the weights exp(s - m), with a thread to a position, so that a weight
costs one exponential and not one in each of 32 lanes; then the values, with a thread to a dimension, four positions
to a step against the six rows of weights in threadgroup memory. `q35_attention_merge` gives a head a threadgroup of
256 threads (a thread to a range for the weights, then a thread to a dimension) where one SIMD group walked the ranges
with an exponential in every lane. `q35_attention`, which gave a (token, head) one threadgroup over the whole cache,
is gone: every decoded token goes by ranges.

The 16 attention layers of one token over a random cache, the kernel and the merge alone:

| Positions | Before | After |
| ---: | ---: | ---: |
| 27,182 | 8.6 ms, 207 GB/s | 4.4 ms, 407 GB/s |
| 131,072 | 35.6 ms, 242 GB/s | 18.0 ms, 476 GB/s |
| 524,288 | 133.1 ms, 258 GB/s | 70.4 ms, 488 GB/s |

Over a long cache both passes are bound by memory, as the weight products are: with the arithmetic of one head in
place of six a token took 70.4 ms where it took 72.4 ms, a quarter of the threadgroups still read 411 GB/s, and the
pass over the keys alone reads 477 GB/s and the one over the values 464 GB/s (measured on the first form of the
kernel, which reads as fast as this one).

Decoding, default sampling, three runs each in turn. The first two rows are fresh prompts (64 and 32 tokens
generated); the others resume a session that was prefilled once (96 tokens generated). The percentages count the
cache with the weights and the state: 15.7 GB and 64 KiB a position.

| Context | Before | After |
| --- | ---: | ---: |
| 65 tokens | 29.9 tok/s (33.5 ms), 76% | 30.0 tok/s (33.4 ms), 77% |
| 1,485 tokens | 28.2 tok/s (35.4 ms), 73% | 29.5 tok/s (33.9 ms), 76% |
| 1.6K tokens | 28.4 tok/s (35.2 ms), 73% | 29.6 tok/s (33.8 ms), 76% |
| 6.1K tokens | 27.3 tok/s (36.6 ms), 72% | 29.0 tok/s (34.5 ms), 76% |
| 26.6K tokens | 23.9 tok/s (41.9 ms), 68% | 26.4 tok/s (37.8 ms), 75% |
| 121K tokens | 15.1 tok/s (66.4 ms), 58% | 19.8 tok/s (50.5 ms), 76% |

At 512K positions the attention would be 70 ms of a token of about 103 ms: 9.7 tok/s and 79%, which is not measured
in the engine (prefilling 512K tokens takes hours).

What the attention costs a token in the engine, as the time of a token against the same run with the attention kernels
skipped (greedy build, 96 tokens, the two run in turn four or five times, the median of the differences; the kernel as
it was then, the same but for how its lane values are written):

| Context | Before | After |
| --- | ---: | ---: |
| 65 to 160 tokens | 0.23 to 0.30 ms | 0.05 to 0.26 ms |
| 1.6K tokens | 1.59 ms | 0.31 to 0.46 ms |
| 6.1K tokens | 3.10 ms | 0.99 ms |
| 26.5K tokens | 8.38 ms | 4.33 ms |

**Ranges.** Short of a tile, more ranges are more threadgroups to start than their shorter walks repay: at 1.6K tokens
16, 32, 64 and 128 ranges cost 0.46, 0.55, 0.80 and 0.80 ms a token (8, 12, 16 and 24 ranges, another time: 0.55,
0.33, 0.31 and 0.25 ms), and at 6.1K tokens 25 ranges of a tile cost 0.99 ms where 32, 64 and 128 shorter ones cost
1.29, 1.35 and 1.44 ms. So a token gets 16 ranges until a range fills a tile, then ranges of one tile up to 128 of
them, then of more tiles. Past 128 ranges nothing changes, and under the old merge more ranges cost more.

Against the policy before it (a range to 16 positions up to 64 ranges, then 64 longer ones), each commit built from a
clean export (the rows in [BENCHMARK.md](BENCHMARK.md)), this one saves 0.2 ms a token at 1.5K tokens (16 ranges of
96 positions for 62 of 24) and 0.2 ms at 121K tokens (119 ranges of four tiles for 64 of 1,896 positions), and it
costs 0.1 to 0.2 ms (0.3 to 0.5%) at 26.5K tokens: 104 ranges of one tile for 64 of 416 positions, which were the
faster in five of six paired runs.

**What was not kept.**

- Scores with a thread to a position (the queries staged as float in threadgroup memory, no reduction at all) read
  as fast at 131K positions and more and cost 0.15 to 0.25 ms a token less at 6K to 26K, but a thread then walks all
  256 dimensions however few positions its tile has: 0.41 ms a token at 65 to 160 tokens, more than the old kernel.
- Tiles of 512 or 1,024 positions (two or four positions to a thread): 71.5 and 74.9 ms at 524,288 positions against
  71.2 ms, and slower below.
- The lane's values as arrays of floats, loaded and multiplied one at a time: 404 GB/s against 487 GB/s. Four heads to
  a reduction, written as a loop over a vector's components: 369 GB/s (written out by hand: 1% better than a
  reduction a head, not worth a form for every number of heads). As with the weight product, how a kernel is written
  decides as much as what it computes, and every form was timed.

**How it was measured.** The standalone timing is right where memory binds, but it shows a short dispatch as faster
than the engine does (the first form of the kernel: 0.34 ms a token at 65 positions, where the engine spent 0.4 to
0.9 ms), so the short contexts were decided in the engine, by paired runs with gaps for the Mac to cool. A decode run at a long context no longer
needs its prefill: a session is prefilled once and its checkpoint written, and each run resumes an APFS clone of the
session directory (`cp -Rc`), which takes a second where the 121K-token prefill took 14 minutes. The first clone makes
APFS allocate the sparse cache file in full (32 GiB for this profile, with nothing written), and the session that was
cloned keeps that until it is removed; a session that is never cloned stays sparse (94 MB at 1.5K tokens).

Greedy output is the same token for token as before at 65 to 6.1K tokens (six prompts, 128 tokens each) and at 121K
tokens. At 26.6K tokens it parts at the 11th token, where the two candidates were one unit of a half apart (24.2344
and 24.2188) and are now equal, so that the lower token wins; the largest logit of each step before agrees within
one such unit. The seven Hugging Face oracles match, and the kernels are checked against NumPy at whole and part
tiles, ranges of several tiles, empty ranges and the tiny model's sizes.

### Qwen3.8 decode over a long reply: heat, and who else is on the GPU (Q4_K_M, 512K YaRN profile)

The decode figures above are of 32 to 96 tokens on a rested machine, a few seconds each. A reply of thousands of
tokens is slower, and slower the longer the machine has been generating.

One generation of 3,072 tokens from rest (the backend alone, its output discarded; the context goes from 7.6K to
10.7K tokens, between the 29.0 tok/s of 6.1K tokens and the 26.4 of 26.6K above), in windows of 10 s:

| Seconds | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 | 110 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tok/s | 27.4 | 26.8 | 26.0 | 25.6 | 25.5 | 25.1 | 25.1 | 25.0 | 24.9 | 24.2 | 23.5 |

That is 25.2 tok/s over the whole of it. The state is the machine's and not the process's: a new backend started 4 s
after such a generation decodes a 65-token prompt at 26.4 tok/s, after 60 s of rest at 30.0 and after two minutes more
at 29.9. Through the gateway to a terminal, replies of 8,192 tokens ran at 23.6, 21.6 and 22.6 tok/s (contexts of 7.8K
to 33.5K tokens) and one of 17,548 tokens at 21.8 tok/s (13 minutes). The next, begun a minute after that one, was
22,844 tokens at 18.6 tok/s (20 minutes, 25.4K to 48.2K tokens): it started at 26.2 tok/s, ran at 18.4 from its fifth
minute to its fourteenth (19.8 while the screen was quiet, the second table below) and at 15.5 in its last, where a
short run gives about 24.6 (between the rows of 26.5K and 121K tokens). By the accounting of the tables above the
long replies read 55 to 65% of 614 GB/s, and the standalone generation 67%, where the short runs read 75%.

It is heat. macOS's thermal pressure level (`notifyutil -g com.apple.system.thermalpressurelevel`) was 0 when that last
reply began and 2 ("heavy") five minutes into it, and 2 to its end, through which the engine went on slowing.
`pmset -g therm` does not tell: it showed no warning after a generation that had slowed by 14% in two minutes. The Mac
was on AC power in the Automatic energy mode (`powermode 0` in `pmset -g`); High Power mode was not tried.

**Who else is on the GPU.** The IORegistry keeps the GPU time of every process (`ioreg -r -c IOGPUDeviceUserClient
-w0`: `accumulatedGPUTime`, in ns, under each `IOUserClientCreator`), and the differences of two readings add up to
the device's utilization, 98% while a reply is generated. During ten minutes of that reply (31.6K to 41.6K tokens of
context), as an agent session in a VS Code window stopped and started again, in windows of 10 s:

| On screen | Engine | WindowServer | VS Code | Terminal | Decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| the reply streaming in Terminal, the VS Code session at work (42 windows) | 75 to 81% | 9 to 11% | 8 to 14% | 0.3% | 17.8 to 18.7 tok/s |
| the reply streaming in Terminal, VS Code idle (8 windows) | 97 to 98% | 0.3 to 0.5% | 0.0% | 0.3% | 19.8 to 19.9 tok/s |

A terminal that shows the reply costs under 1% of the GPU's time, WindowServer's part included. An editor window that
animates takes a fifth of the accounted time and 7% of the speed (18.4 against 19.8 tok/s): the engine does a token in
42 ms of its own accounted time while it shares and in 49 ms when it does not, so what is accounted to the others is
not all lost to it. The decode figures of the three sections above and their rows in [BENCHMARK.md](BENCHMARK.md)
were measured from such a session, so a quiet screen should read a few percent higher: the gateway's first short
replies, with VS Code idle, ran at 30.8 tok/s at 2.5K to 3K tokens of context, where the 1,485-token row has 29.4.
The two were not measured side by side.

**How it was measured.** With no load of its own: every 10 s the token count of the session that is generating
(`end_offset` in its `context.meta`), the two readings above and the thermal level. No model was run for the second
table.

### Qwen3.8 video input

A video is read by the input frontend (AVFoundation decode, Pillow-exact resize, one pair of frames to a group of
patches) and by the backend as a series of pictures, one for each group, which the vision tower takes as frames of one
call (each attends only to itself, so a video of any length goes through in batches that fit the tower's 16,384
patches). A 30-second clip of 640 x 360 at 24 fps (720 frames, 1.7 MB; Q4_K_M, Apple M5 Max): the frontend takes 0.4 s
to decode it, sample 60 frames at 2 a second, resize and patch them; the prompt is 6,867 tokens (30 groups of 220 pad
tokens and the times), and the backend prefills it in 14.7 s (468 tok/s, tower included), about what 6.9K tokens of
text cost (Q4_K_M predecoded prefill is 470 to 600 tok/s), so the tower is a small part of it. The frames' size is
what the video processor gives: a clip of this length is read at its own size, a longer or larger one is scaled down
so that all its frames together stay within 24 Mi pixels and none has more than 768 merged patches (at most about
12,300 pad tokens a video, and about ten tokens of time for each group).
