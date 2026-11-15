#!/usr/bin/env python3
"""End-to-end check of the DeepSeek-V2-Lite engine against Hugging Face oracles.

For every oracle captured by tools/deepseek_v2_export/capture_hf_oracle.py this
runs the real input frontend, backend and output frontend, then compares the
prompt and generated token IDs in the session history with the oracle.

A mismatch is reported as a near-tie only when the oracle's own top-two logit
margin at that step is below NEAR_TIE; anything else is a failure.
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

BUILD = Path("build/deepseek-v2-lite-chat")
NEAR_TIE = 0.25


def wait_for(path, seconds):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if path.exists():
            return
        time.sleep(0.2)
    raise RuntimeError(f"timed out waiting for {path}")


def run_case(oracle_path, timeout):
    oracle = np.load(oracle_path)
    meta = json.loads(Path(str(oracle_path) + ".json").read_text())
    if "user_prompt" not in meta:
        raise RuntimeError("oracle lacks user_prompt; recapture it")
    expected_prompt = oracle["prompt_ids"].tolist()
    expected = oracle["generated_ids"].tolist()
    limit = len(expected) if not meta["ended_with_eos"] else min(512, len(expected) + 8)

    session_id = subprocess.run([BUILD / "deepseek_v2_session_create"], check=True,
                                capture_output=True, text=True).stdout.strip()
    session = Path.home() / ".moirae" / "session" / session_id
    output = subprocess.Popen([BUILD / "deepseek_v2_output_frontend", "--session-id", session_id],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    backend = None
    try:
        wait_for(session / "output.sock", 30)
        backend = subprocess.Popen(
            [BUILD / "fp16" / "deepseek_v2_backend", "--session-id", session_id,
             "--shutdown-on-complete"],
            env=dict(os.environ, MOIRAE_QWEN_MAX_GEN_TOKENS=str(limit)),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        wait_for(session / "backend.sock", 120)
        frontend = subprocess.run(
            [BUILD / "deepseek_v2_input_frontend", "--session-id", session_id,
             "--prompt", meta["user_prompt"]], check=True, capture_output=True, text=True)
        prompt_count = int(re.search(r"Tokenized (\d+) tokens", frontend.stdout).group(1))
        log, _ = backend.communicate(timeout=timeout)
        done = re.search(r"Generation complete: (\d+) tokens( \(EOS\))? in ([\d.]+) seconds", log)
        if not done:
            raise RuntimeError("backend did not complete:\n" + log)
        count, eos, seconds = int(done.group(1)), bool(done.group(2)), float(done.group(3))
        tokens = np.fromfile(session / "history.tokens", dtype=np.uint32,
                             count=prompt_count + count).tolist()
    finally:
        if backend and backend.poll() is None:
            backend.terminate()
        output.terminate()
        output.wait()

    name = oracle_path.name
    if tokens[:prompt_count] != expected_prompt:
        print(f"FAIL {name}: prompt tokenization differs "
              f"({prompt_count} vs {len(expected_prompt)} tokens)")
        return False
    actual = tokens[prompt_count:]
    for step, (a, e) in enumerate(zip(actual, expected)):
        if a != e:
            top = oracle["top_logits"][step]
            margin = float(top[0] - top[1])
            runner_up = int(oracle["top_ids"][step][1])
            if margin < NEAR_TIE and a == runner_up:
                print(f"NEAR-TIE {name}: {step} tokens match, then oracle margin "
                      f"{margin:.3f} between {e} and {a}")
                return True
            print(f"FAIL {name}: step {step} got {a}, expected {e} (oracle margin {margin:.3f})")
            return False
    if len(actual) != len(expected) or eos != meta["ended_with_eos"]:
        print(f"FAIL {name}: generated {len(actual)} tokens (EOS={eos}), "
              f"expected {len(expected)} (EOS={meta['ended_with_eos']})")
        return False
    print(f"PASS {name}: {prompt_count} prompt + {len(actual)} generated tokens match"
          f"{' through EOS' if eos else ''} ({seconds:.2f} s)")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle-dir", type=Path,
                        default=Path.home() / ".moirae/bin/deepseek-v2-lite-chat/oracles")
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()
    oracles = sorted(args.oracle_dir.glob("*.npz"))
    if not oracles:
        sys.exit(f"no oracles in {args.oracle_dir}; run capture_hf_oracle.py first")
    results = [run_case(path, args.timeout) for path in oracles]
    if not all(results):
        sys.exit(1)
    print(f"All {len(results)} oracle cases passed")


if __name__ == "__main__":
    main()
