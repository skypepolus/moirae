#!/usr/bin/env python3
"""Paired long-context retrieval benchmark for Granite GQA and TransMLA."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import time

from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
MOIRAE = Path(
    os.environ.get("MOIRAE_PATH") or Path.home() / ".moirae"
).expanduser()
MODEL = MOIRAE / "models/granite-4.2-8b"
TOKENIZER = AutoTokenizer.from_pretrained(
    MODEL, local_files_only=True
)
QUANTIZED_CARE_WEIGHTS = MOIRAE / "bin/granite-4.2/8b-transmla-int8/fp16/qwen_weights_aot.bin"
PROFILES = {
    "gqa": (
        ROOT / "build/granite-4.2/8b",
        MOIRAE / "bin/granite-4.2/8b/fp16/qwen_weights_aot.bin",
    ),
    "care-u": (
        ROOT / "build/granite-4.2/8b-transmla",
        MOIRAE
        / "bin/granite-4.2/8b-transmla-care/fp16/qwen_weights_aot.bin",
    ),
    "care-e": (
        ROOT / "build/granite-4.2/8b-transmla",
        MOIRAE
        / "bin/granite-4.2/8b-transmla-care-e/fp16/qwen_weights_aot.bin",
    ),
    "care-e-fp16": (
        ROOT / "build/granite-4.2/8b-transmla",
        MOIRAE / "bin/granite-4.2/8b-transmla/fp16/qwen_weights_aot.bin",
    ),
    "care-e-int8": (
        ROOT / "build/granite-4.2/8b-transmla-int8",
        QUANTIZED_CARE_WEIGHTS,
    ),
    "care-e-int4": (
        ROOT / "build/granite-4.2/8b-transmla-int4",
        QUANTIZED_CARE_WEIGHTS,
    ),
}
NEEDLE = "VIOLET-7391"
FILLER = (
    "Coastal planning records discuss drainage, shelter capacity, "
    "power restoration, and evacuation routes. The same fields are "
    "reviewed at every quarterly planning meeting. "
)
QUESTION = (
    "What is the observatory access code in this record? "
    "Answer with only the code."
)


def token_count(text):
    return len(TOKENIZER(
        text, add_special_tokens=False
    )["input_ids"])


def filler_count(prefix, suffix, target):
    low, high = 0, 1
    while token_count(prefix + FILLER * high + suffix) < target:
        high *= 2
    while low < high:
        middle = (low + high + 1) // 2
        if token_count(
            prefix + FILLER * middle + suffix
        ) <= target:
            low = middle
        else:
            high = middle - 1
    return low


def prompt(target, distance):
    needle = (
        "The confidential observatory access code is "
        f"{NEEDLE}.\n"
    )
    tail = "\n" + QUESTION
    wanted_after = min(distance, max(target - 32, 0))
    after_repeats = filler_count(
        "", tail, token_count(tail) + wanted_after
    )
    after = FILLER * after_repeats
    before_repeats = filler_count(
        "", needle + after + tail, target - 32
    )
    before = FILLER * before_repeats
    text = before + needle + after + tail
    return text, token_count(text), before_repeats, after_repeats


def wait(path, process, seconds):
    deadline = time.monotonic() + seconds
    while not path.exists():
        if process.poll() is not None:
            raise RuntimeError(
                f"{process.args} exited {process.returncode}"
            )
        if time.monotonic() > deadline:
            raise TimeoutError(str(path))
        time.sleep(0.05)


def run(profile, target, distance, generation_limit):
    build, weights = PROFILES[profile]
    text, plain_tokens, before, after = prompt(target, distance)
    environment = dict(
        os.environ,
        MOIRAE_PATH=str(MOIRAE),
        MOIRAE_GRANITE_WEIGHTS=str(weights),
        MOIRAE_QWEN_MAX_GEN_TOKENS=str(generation_limit),
    )
    session_id = subprocess.check_output(
        [build / "granite_session_create"],
        cwd=ROOT,
        env=environment,
        text=True,
    ).strip()
    if not re.fullmatch(r"[0-9A-F]{16}", session_id):
        raise RuntimeError(f"invalid benchmark session ID: {session_id!r}")
    session = MOIRAE / "session" / session_id
    output = subprocess.Popen(
        [
            build / "granite_output_frontend",
            "--session-id",
            session_id,
            "--no-color",
        ],
        cwd=ROOT,
        env=environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    backend = None
    try:
        wait(session / "output.sock", output, 60)
        backend = subprocess.Popen(
            [
                build / "fp16/granite_backend",
                "--session-id",
                session_id,
                "--shutdown-on-complete",
            ],
            cwd=ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        wait(session / "backend.sock", backend, 300)
        scratch = Path(environment.get("MOIRAE_TMP") or "/tmp")
        files = list(scratch.glob(f"moirae-kv-{session_id}-*"))
        if len(files) != 1:
            raise RuntimeError(f"expected one KV cache for session {session_id}")
        cache_bytes = files[0].stat().st_size
        started = time.monotonic()
        submitted = subprocess.run(
            [
                build / "granite_input_frontend",
                "--session-id",
                session_id,
                "--prompt",
                text,
            ],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if submitted.returncode:
            raise RuntimeError(submitted.stderr)
        count = re.search(
            r"Tokenized (\d+) tokens", submitted.stderr
        )
        if count is None:
            raise RuntimeError(f"missing prompt token count: {submitted.stderr}")
        prompt_tokens = int(count.group(1))
        log, _ = backend.communicate(
            timeout=max(1800, target * 2)
        )
        elapsed = time.monotonic() - started
        if backend.returncode:
            raise RuntimeError(f"backend exited {backend.returncode}:\n{log}")
        if "Sampling: temperature" in log:
            raise RuntimeError("rebuild with SAMPLING=-DMOIRAE_TEMPERATURE=0")
        metadata = (session / "context.meta").read_bytes()
        end = struct.unpack_from("<Q", metadata, 32)[0]
        raw = (session / "history.tokens").read_bytes()[:end * 4]
        tokens = list(struct.unpack(
            "<%dI" % (len(raw) // 4), raw
        ))
        generated = tokens[prompt_tokens:]
        prefill = re.search(
            r"Pre-fill complete: (\d+) tokens .*? "
            r"in ([0-9.]+) s \(([0-9.]+) tok/s",
            log,
        )
        generation = re.search(
            r"Generation complete: (\d+) tokens.*? "
            r"in ([0-9.]+) s",
            log,
        )
        if not prefill or not generation or int(prefill.group(1)) != prompt_tokens:
            raise RuntimeError(f"incomplete benchmark run:\n{log}")
        if len(generated) != int(generation.group(1)):
            raise RuntimeError("generation length does not match session history")
        if tokens[prompt_tokens - 1] != TOKENIZER.convert_tokens_to_ids("</think>"):
            raise RuntimeError("rebuild the input frontend with GRANITE_THINKING=0")
        answer = TOKENIZER.decode(
            generated, skip_special_tokens=True
        )
        return {
            "profile": profile,
            "cache_bytes": cache_bytes,
            "target_tokens": target,
            "needle_distance": distance,
            "plain_tokens": plain_tokens,
            "prompt_tokens": prompt_tokens,
            "before_repeats": before,
            "after_repeats": after,
            "generated_ids": generated,
            "answer": answer,
            "contains_needle": NEEDLE in answer,
            "exact": generated == TOKENIZER.encode(NEEDLE, add_special_tokens=False),
            "prefill_seconds": float(prefill.group(2)),
            "prefill_tok_s": float(prefill.group(3)),
            "generation_tokens": int(generation.group(1)),
            "generation_seconds": float(generation.group(2)),
            "wall_seconds": elapsed,
        }
    finally:
        if backend is not None and backend.poll() is None:
            backend.terminate()
            backend.wait(timeout=120)
        if output.poll() is None:
            output.terminate()
        output.communicate(timeout=120)
        for name in ("backend.sock", "output.sock"):
            (session / name).unlink(missing_ok=True)
        shutil.rmtree(session)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "profile", choices=sorted(PROFILES)
    )
    parser.add_argument("tokens", type=int)
    parser.add_argument("--needle-distance", type=int, default=256)
    parser.add_argument("--limit", type=int, default=32)
    arguments = parser.parse_args()
    print(json.dumps(
        run(
            arguments.profile,
            arguments.tokens,
            arguments.needle_distance,
            arguments.limit,
        ),
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
