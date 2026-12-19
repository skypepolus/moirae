# Benchmark Log

Append-only log of benchmark results, one row per run, keyed by the git commit
that was benchmarked. Analysis and lessons live in [PERFORMANCE.md](PERFORMANCE.md);
this file only accumulates numbers.

## How to add a result

Run, from a clean commit with the backend for that precision built:

```
python3 tests/benchmark_log.py --engine qwen --precision q8_0
```

This runs the 1.4K-token prompt, then appends a row keyed by `git rev-parse --short HEAD`
(`-dirty` suffix with `--allow-dirty`). `--dry-run` prints the row only. Commit the new
row in a follow-up commit; it names the benchmarked commit, not its own.

To add a row by hand instead:

1. Build and run the benchmark at a clean commit (`git rev-parse --short HEAD`).
2. Append one row to the table below. Never edit or reorder earlier rows.
3. Commit the row with the code it measures, or in a follow-up commit that
   names the benchmarked commit.

Columns:

- **Commit:** short hash of the code that was measured.
- **Date:** run date (YYYY-MM-DD).
- **Hardware:** machine used.
- **Model / Precision:** backend and weight format.
- **Prompt tok:** prompt length in tokens.
- **Gen cap:** maximum generated tokens.
- **Prefill / Decode:** throughput in tok/s (blank if not measured).
- **Notes:** caveats (trial count, thermal state, serialized or not).

Results are single trials unless noted, and are specific to the stated
hardware and prompt; see the caveats in PERFORMANCE.md.

A decode figure is the mean over the tokens a run generated (at most its Gen
cap). A run of 32 to 96 tokens is over in seconds and starts from a rested
machine; a reply of thousands of tokens is slower as the machine heats, and so
is anything measured while another program draws on the GPU (PERFORMANCE.md,
"Qwen3.8 decode over a long reply").

## Results

| Commit | Date | Hardware | Model / Precision | Prompt tok | Gen cap | Prefill (tok/s) | Decode (tok/s) | Notes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 061f78e | 2026-11-17 | Apple M5 Max | Qwen 2.5 32B FP16 | 1452 | 32 | 156.67 | 6.72 | Baseline from PERFORMANCE.md serialized comparison; commit is HEAD when logged, not re-measured |
| 061f78e | 2026-11-17 | Apple M5 Max | Qwen 2.5 32B Q8_0 | 1452 | 32 | 220.90 | 8.31 | same |
| 061f78e | 2026-11-17 | Apple M5 Max | Qwen 2.5 32B Q4_K_M | 1452 | 32 | 224.72 | 9.59 | same |
| 061f78e | 2026-11-17 | Apple M5 Max | DeepSeek-R1-Distill-Qwen-32B FP16 | 1438 | 32 | 144.83 | 6.64 | same |
| 061f78e | 2026-11-17 | Apple M5 Max | DeepSeek-R1-Distill-Qwen-32B Q8_0 | 1438 | 32 | 208.86 | 8.17 | same |
| 061f78e | 2026-11-17 | Apple M5 Max | DeepSeek-R1-Distill-Qwen-32B Q4_K_M | 1438 | 32 | 264.64 | 9.43 | same |
| 981e4e9 | 2026-11-17 | Apple M5 Max | Qwen 2.5 32B FP16 | 1452 | 32 | 432.24 | 7.36 | serialized, single trial |
| 981e4e9 | 2026-11-17 | Apple M5 Max | Qwen 2.5 32B Q8_0 | 1452 | 32 | 481.33 | 14.47 | serialized, single trial |
| 981e4e9 | 2026-11-17 | Apple M5 Max | Qwen 2.5 32B Q4_K_M | 1452 | 32 | 217.74 | 18.50 | serialized, single trial |
| 981e4e9 | 2026-11-17 | Apple M5 Max | DeepSeek-R1-Distill-Qwen-32B FP16 | 1438 | 32 | 146.49 | 7.29 | serialized, single trial |
| 981e4e9 | 2026-11-17 | Apple M5 Max | DeepSeek-R1-Distill-Qwen-32B Q8_0 | 1438 | 32 | 208.48 | 14.49 | serialized, single trial |
| 981e4e9 | 2026-11-17 | Apple M5 Max | DeepSeek-R1-Distill-Qwen-32B Q4_K_M | 1438 | 32 | 199.10 | 18.52 | serialized, single trial |
| 835ffb9 | 2026-11-26 | Apple M5 Max | RWKV-7 1.5B FP16 | 2 | 8 | 4.77 | 9.07 | exact oracle sequence; 359 dispatches/token |
| 835ffb9 | 2026-11-26 | Apple M5 Max | RWKV-7 1.5B Q8_0 | 2 | 8 | 5.85 | 9.61 | exact oracle sequence; 144 selective Q8 tensors |
| 4744794 | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 1485 | 32 | 501.07 | 16.46 | before the decode work; default sampling, median of 3, the four commits run in rotation from clean exports |
| 9bf8808 | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 1485 | 32 | 505.89 | 20.12 | sampler keeps the top-k as it reads; same method |
| f75aa3d | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 1485 | 32 | 504.88 | 23.36 | Q4_K scales read at fixed offsets in the decode GEMV; same method |
| bd2fdc4 | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 1485 | 32 | 511.25 | 25.05 | four values to a load in q35_dense_f16; same method |
| 4744794 | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 65 | 64 | 63.65 | 16.35 | short prompt, before the decode work; same method |
| 9bf8808 | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 65 | 64 | 65.55 | 20.95 | short prompt; same method |
| f75aa3d | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 65 | 64 | 65.20 | 24.39 | short prompt; same method |
| bd2fdc4 | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 65 | 64 | 64.63 | 26.28 | short prompt; same method (about 413 GB/s, 67% of 614 GB/s) |
| ae7f756 | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 1485 | 32 | 491.97 | 24.93 | control, the code of bd2fdc4 again; default sampling, median of 3, the five commits run in rotation from clean exports, with Spotlight and OneDrive busy (about 350% CPU) |
| a983159 | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 1485 | 32 | 490.81 | 26.04 | 16 weights a lane in the Q4_K decode GEMV; same method |
| 1172350 | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 1485 | 32 | 490.61 | 27.03 | q35_add_norm for a decoded token; same method |
| 86a0fa4 | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 1485 | 32 | 489.48 | 27.69 | both DeltaNet projections in one dispatch; same method |
| 9b2600c | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 1485 | 32 | 490.12 | 28.08 | no GPU argmax in a sampling build; same method |
| ae7f756 | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 65 | 64 | 62.05 | 26.23 | short prompt, control; same method |
| a983159 | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 65 | 64 | 61.86 | 27.38 | short prompt; same method |
| 1172350 | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 65 | 64 | 60.86 | 28.66 | short prompt; same method |
| 86a0fa4 | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 65 | 64 | 61.23 | 29.56 | short prompt; same method |
| 9b2600c | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 65 | 64 | 62.38 | 29.79 | short prompt; same method (about 468 GB/s, 76% of 614 GB/s) |
| b37e7da | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 1485 | 32 | 495.38 | 28.10 | control, the code of 9b2600c again; default sampling, median of 3, the four commits run in rotation from clean exports, with Spotlight and OneDrive busy (about 265% CPU) |
| d28fd66 | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 1485 | 32 | 495.82 | 28.74 | q35_attention_merge on 256 threads a head; same method |
| 1a75b02 | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 1485 | 32 | 495.95 | 29.18 | q35_attention_split walks its range in tiles; same method |
| fbb927b | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 1485 | 32 | 495.32 | 29.36 | 16 attention ranges until a range fills a tile; same method (about 464 GB/s, 75.5% of 614 GB/s, counting 64 KiB of cache a position with the 15.7 GB of weights and state) |
| b37e7da | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 65 | 64 | 62.45 | 29.72 | short prompt, control; same method |
| d28fd66 | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 65 | 64 | 62.53 | 29.70 | short prompt; same method |
| 1a75b02 | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 65 | 64 | 62.88 | 29.78 | short prompt; same method |
| fbb927b | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 65 | 64 | 62.76 | 29.77 | short prompt; same method (about 468 GB/s, 76.2% of 614 GB/s) |
| b37e7da | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 26533 | 96 | | 24.01 | long context, control: each run resumes a clone of one session (26,471 tokens, prefilled once by this commit at 386 tok/s) and takes a 62-token prompt (35 tok/s), so Prompt tok is the context that decoding starts from; default sampling, median of 3, the four commits in rotation from clean exports, Spotlight and OneDrive busy as above |
| d28fd66 | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 26533 | 96 | | 24.54 | long context; same method |
| 1a75b02 | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 26533 | 96 | | 26.64 | long context; same method |
| fbb927b | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 26533 | 96 | | 26.52 | long context; same method (about 463 GB/s, 75.3% of 614 GB/s). Under 1a75b02 here, and by 0.3% in a paired rerun of six (26.54 against 26.62): 104 ranges of a tile against 64 of 416 positions |
| b37e7da | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 121133 | 96 | | 15.09 | long context, control: the same from a session of 121,071 tokens (prefilled at 147 tok/s; the 62-token prompt at 22 tok/s) |
| d28fd66 | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 121133 | 96 | | 15.33 | long context; same method |
| 1a75b02 | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 121133 | 96 | | 19.76 | long context; same method |
| fbb927b | 2026-12-18 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 121133 | 96 | | 19.85 | long context; same method (about 469 GB/s, 76.4% of 614 GB/s) |
| 2884b6f-dirty | 2026-12-19 | Apple M5 Max | Qwen3.8-27B 512K YaRN Q4_K_M | 7599 | 3072 | 449.40 | 25.23 | sustained: one generation from a rested machine, 27.4 tok/s in its first 10 s and 23.5 in its last, as the machine heats; single trial, default sampling, the backend alone with its output discarded, an agent session at work in VS Code; working tree, whose only code changes from the commit are log lines |
