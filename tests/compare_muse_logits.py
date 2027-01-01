#!/usr/bin/env python3
"""Next-token logits of Muse builds on one token history: how far a profile moves the model's output.

Each build's muse_logits takes the same text through the prompt path and writes the logits after every
--stride-th position. The first profile is the reference. For every such position this reports whether
the other profile picks the same token, the divergence of its distribution from the reference's, and the
difference of the logits of the reference's ten likeliest tokens.

    make muse_logits && make MUSE_W4A8=1 muse_logits
    python3 tests/compare_muse_logits.py --profiles fp16,w4a8
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(os.environ.get("MOIRAE_PATH") or Path.home() / ".moirae").expanduser().resolve()
BASE = "muse-glimmer-1.5-30b"
PROFILES = {"fp16": BASE, "kivi": BASE + "-kivi8-g128", "w4a8": BASE + "-w4a8"}
MAKE = {"fp16": "", "kivi": "MUSE_KIVI8_G128=1 ", "w4a8": "MUSE_W4A8=1 "}
VOCAB, BOS = 202048, 200000


def tokenize(text, count):
    records = [line.encode() + b"\0" for line in text.splitlines(keepends=True) if line.strip()]
    result = subprocess.run([ROOT / "build/bpe_tokenize_cli", ASSETS / "bin" / BASE / "muse_vocab_aot.bin"],
                            input=b"".join(records), capture_output=True, check=True, timeout=120)
    lines = result.stdout.decode().splitlines()
    if len(lines) != len(records) or "ERROR" in lines:
        raise RuntimeError("AOT tokenization failed")
    ids = [BOS] + [int(value) for line in lines for value in line.split()]
    if len(ids) < count:
        raise SystemExit("the text has only %d tokens" % len(ids))
    return np.array(ids[:count], dtype="<u4")


def log_probabilities(logits):
    values = logits.astype(np.float64)
    values -= values.max(axis=1, keepdims=True)
    return values - np.log(np.exp(values).sum(axis=1, keepdims=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profiles", default="fp16,w4a8", help="reference first: " + ", ".join(PROFILES))
    parser.add_argument("--text", type=Path, default=ROOT / "ARCHITECTURE.md")
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--chunk", type=int, help="prompt chunk (default: the engine's)")
    args = parser.parse_args()
    profiles = args.profiles.split(",")
    if len(profiles) < 2 or any(profile not in PROFILES for profile in profiles):
        parser.error("name at least two of " + ", ".join(PROFILES))
    tools = {profile: ROOT / "build" / PROFILES[profile] / "q4_k/muse_logits" for profile in profiles}
    for profile, tool in tools.items():
        if not tool.exists():
            raise SystemExit("build it first: make %smuse_logits" % MAKE[profile])
    tokens = tokenize(args.text.read_text(), args.tokens)
    positions = args.tokens // args.stride
    environment = dict(os.environ)
    if args.chunk:
        environment["MUSE_TEST_CHUNK"] = str(args.chunk)
    weights = ASSETS / "bin" / BASE / "q4_k/muse_glimmer_weights_aot.bin"
    logits = {}
    with tempfile.TemporaryDirectory(prefix="muse-logits-", dir="/tmp") as directory:
        work = Path(directory)
        tokens.tofile(work / "tokens.bin")
        for profile, tool in tools.items():
            subprocess.run([tool, weights, work / "tokens.bin", work / "logits.bin", str(args.stride)],
                           cwd=ROOT, env=environment, check=True, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=3600)
            data = np.fromfile(work / "logits.bin", dtype=np.float16)
            if data.size != positions * VOCAB or not np.isfinite(data).all():
                raise RuntimeError("%s wrote %d logits, some perhaps not finite" % (profile, data.size))
            logits[profile] = data.reshape(positions, VOCAB)
    reference = logits[profiles[0]]
    expected = log_probabilities(reference)
    order = np.argsort(reference, axis=1)[:, ::-1][:, :10]
    rows = np.arange(positions)[:, None]
    top = reference[rows, order].astype(np.float64)
    margin = top[:, 0] - top[:, 1]
    # What the text itself continues with, for the tokens that have a successor.
    following = tokens[args.stride::args.stride][:positions]
    for profile in profiles[1:]:
        candidate = logits[profile]
        same = candidate.argmax(axis=1) == reference.argmax(axis=1)
        actual = log_probabilities(candidate)
        divergence = (np.exp(expected) * (expected - actual)).sum(axis=1)
        delta = candidate[rows, order].astype(np.float64) - top
        known = np.arange(len(following))
        print(json.dumps({
            "profile": profile, "reference": profiles[0], "tokens": args.tokens, "positions": positions,
            "same_choice": float(same.mean()),
            "different_choices": int((~same).sum()),
            "reference_margin_where_different": {
                "median": float(np.median(margin[~same])) if (~same).any() else None,
                "largest": float(margin[~same].max()) if (~same).any() else None},
            "kl_divergence_nats": {"mean": float(divergence.mean()), "median": float(np.median(divergence)),
                                   "p99": float(np.quantile(divergence, 0.99))},
            "top10_logit_difference": {"rms": float(np.sqrt((delta ** 2).mean())),
                                       "largest": float(np.abs(delta).max())},
            "text_log_likelihood": {
                profiles[0]: float(expected[known, following].mean()),
                profile: float(actual[known, following].mean()),
                "difference_standard_error": float(
                    (actual[known, following] - expected[known, following]).std(ddof=1) / np.sqrt(len(known)))},
        }), flush=True)


if __name__ == "__main__":
    main()
