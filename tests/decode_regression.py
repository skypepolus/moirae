#!/usr/bin/env python3
"""Decode regression check for the Qwen 2.5 32B and DeepSeek-R1 32B backends.

There is no reference-implementation oracle for these engines, so this records
the greedy token IDs a backend generates for a fixed set of prompts and later
compares a rebuilt backend against that recording.  It also reports decode
throughput.  Use --capture before a kernel change and --compare after it.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

MOIRAE = Path(os.environ.get("MOIRAE_PATH") or Path.home() / ".moirae")

PROMPTS = [
    "Explain in three sentences why the sky is blue.",
    "Write a Python function that checks whether a string is a palindrome.",
    "请用两句话介绍一下长城的历史。",
    "Coastal planning improves resilient power drainage shelters and evacuation routes. " * 130,
]
ENGINES = {
    "qwen": ("build/qwen2.5", "qwen", "build/qwen2.5/32b/{p}/qwen_backend",
             "MOIRAE_QWEN_WEIGHTS", "bin/qwen2.5/32b/{p}/qwen_weights_aot.bin"),
    "deepseek-r1": ("build/deepseek-r1-distill-qwen-32b", "deepseek",
                    "build/deepseek-r1-distill-qwen-32b/{p}/deepseek_backend",
                    "MOIRAE_DEEPSEEK_WEIGHTS",
                    "bin/deepseek-r1-distill-qwen-32b/{p}/qwen_weights_aot.bin"),
}


def wait_for(path, seconds):
    deadline = time.time() + seconds
    while not path.exists():
        if time.time() > deadline:
            raise RuntimeError(f"timed out waiting for {path}")
        time.sleep(0.2)


def run(engine, precision, prompt, max_tokens):
    tools, prefix, backend, weights_env, weights = ENGINES[engine]
    tools = Path(tools)
    env = dict(os.environ, MOIRAE_QWEN_MAX_GEN_TOKENS=str(max_tokens))
    env[weights_env] = str(MOIRAE / weights.format(p=precision))
    session_id = subprocess.run([tools / f"{prefix}_session_create"], check=True,
                                capture_output=True, text=True).stdout.strip()
    session = MOIRAE / "session" / session_id
    output = subprocess.Popen([tools / f"{prefix}_output_frontend", "--session-id", session_id],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    process = None
    try:
        wait_for(session / "output.sock", 30)
        process = subprocess.Popen(
            [backend.format(p=precision), "--session-id", session_id, "--shutdown-on-complete"],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        wait_for(session / "backend.sock", 300)
        frontend = subprocess.run(
            [tools / f"{prefix}_input_frontend", "--session-id", session_id, "--prompt", prompt],
            check=True, capture_output=True, text=True)
        prompt_count = int(re.search(r"Tokenized (\d+) tokens", frontend.stderr).group(1))
        log, _ = process.communicate(timeout=1800)
    finally:
        if process and process.poll() is None:
            process.terminate()
        output.terminate()
        output.wait()
    done = re.search(r"Generation complete: (\d+) tokens in [\d.]+ s \(([\d.]+) tok/s", log)
    if not done:
        raise RuntimeError("backend did not complete:\n" + log)
    count = int(done.group(1))
    tokens = np.fromfile(session / "history.tokens", dtype=np.uint32, count=prompt_count + count)
    pre = re.search(r"Pre-fill complete: \d+ tokens .*?\(([\d.]+) tok/s", log)
    stats = {"decode_tok_s": float(done.group(2)), "prompt_tokens": prompt_count,
             "prefill_tok_s": float(pre.group(1)) if pre else None}
    return tokens[prompt_count:].tolist(), stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=sorted(ENGINES), required=True)
    parser.add_argument("--precision", choices=("fp16", "q8_0", "q4_k_m"), required=True)
    parser.add_argument("--max-tokens", type=int, default=48)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--capture", type=Path)
    mode.add_argument("--compare", type=Path)
    args = parser.parse_args()

    results = []
    for index, prompt in enumerate(PROMPTS):
        ids, stats = run(args.engine, args.precision, prompt, args.max_tokens)
        speed = stats["decode_tok_s"]
        results.append({"ids": ids, "decode_tok_s": speed})
        print(f"prompt {index}: {len(ids)} tokens, decode {speed:.2f} tok/s", flush=True)

    if args.capture:
        args.capture.parent.mkdir(parents=True, exist_ok=True)
        args.capture.write_text(json.dumps(results) + "\n")
        print(f"Captured {args.capture}")
        return
    baseline = json.loads(args.compare.read_text())
    failed = False
    for index, (new, old) in enumerate(zip(results, baseline)):
        same = next((i for i, (a, b) in enumerate(zip(new["ids"], old["ids"])) if a != b),
                    min(len(new["ids"]), len(old["ids"])))
        identical = new["ids"] == old["ids"]
        failed |= not identical
        print(f"prompt {index}: {'identical' if identical else f'DIFFERS after {same} tokens'}; "
              f"decode {old['decode_tok_s']:.2f} -> {new['decode_tok_s']:.2f} tok/s")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
