#!/usr/bin/env python3
"""Paired end-to-end Granite 30B Extended decode, in decimal GB/s (not hardware counters)."""
import argparse
from contextlib import contextmanager
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import struct
import subprocess
import tempfile
import time

if __package__:
    from .test_greedy_oracle import wait_for
else:
    from test_greedy_oracle import wait_for


ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(os.environ.get("MOIRAE_PATH") or Path.home() / ".moirae").expanduser().resolve()
MODEL = ASSETS / "bin/granite-4.2/30b"
WEIGHTS = MODEL / "q4_k_m/qwen_weights_aot.bin"
PEAK = 614.0
TARGET = 0.66 * PEAK
SAMPLING = "temperature 1, top-k 0, top-p 0.95, seed 21."
FILLER = "Coastal planning improves resilient power drainage shelters and evacuation routes. "
TASK = ("Write a detailed 1,000-word report about the requirements of a modern coastal "
        "evacuation plan, including concrete examples, in English.")


def weight_bytes():
    with WEIGHTS.open("rb") as stream:
        magic, version, count, _, total, _ = struct.unpack("<4sIIIQQ", stream.read(32))
        if (magic, version, count, total) != (b"AOTW", 1, 579, WEIGHTS.stat().st_size):
            raise ValueError(f"Expected the Granite 4.2 30B AOT: {WEIGHTS}")
        entries = [struct.unpack("<40sIIQQ", stream.read(64)) for _ in range(count)]
    sizes = {name.rstrip(b"\0"): size for name, _, _, _, size in entries}
    # Each decode uses one embedding row, not the whole table or any page padding.
    embedding = sizes.pop(b"token_embd.weight")
    return sum(sizes.values()) + embedding // 100352


def kivi_cache_bytes(previous, layers, width):
    tails = previous % 128 + min(previous, 128)
    codes = (2 * previous - tails) * layers * width
    return codes + (codes // 128) * 4 + tails * layers * width * 2


def cache_bytes(previous, kivi):
    return kivi_cache_bytes(previous, 64, 1024) if kivi else 64 * 1024 * 4 * previous


def thermal_pressure():
    if not shutil.which("notifyutil"):
        return None
    reading = subprocess.check_output(
        ["notifyutil", "-g", "com.apple.system.thermalpressurelevel"], text=True)
    return int(reading.split()[-1])


def measure(log, prior, added, tokens, kivi, weights):
    pre = re.search(r"Pre-fill complete: (\d+) tokens from offset (\d+) in ([\d.]+) s", log)
    done = re.search(r"Generation complete: (\d+) tokens in ([\d.]+) s .*?context: (\d+)/(\d+) tokens", log)
    length = prior + added
    if (not pre or not done or int(pre[1]) != added or int(pre[2]) != prior or
            int(done[1]) != tokens or int(done[3]) != length + tokens or
            int(done[4]) != (524288 if kivi else 278528)):
        raise RuntimeError("Incomplete measured run or unexpected context:\n" + log)
    if ("KIVI" in log) != kivi:
        raise RuntimeError("Unexpected cache profile:\n" + log)
    sampling = re.search(r"Sampling: (.*)", log)
    if not sampling or sampling[1] != SAMPLING or "Repetition penalty:" in log:
        raise RuntimeError("Rebuild with default Granite sampling and SAMPLING=-DMOIRAE_SEED=21:\n" + log)
    seconds = float(done[2])
    traffic = sum(cache_bytes(length + i, kivi) for i in range(tokens))
    gb_s = (weights * tokens + traffic) / seconds / 1e9
    return dict(profile="kivi" if kivi else "baseline", prompt=added, active=length, tokens=tokens,
                sampling=sampling[1], prefill_s=float(pre[3]), decode_s=seconds,
                tokens_s=tokens / seconds, weights_bytes_per_token=weights, mean_cache_bytes=traffic / tokens,
                effective_GB_s=gb_s, percent=100 * gb_s / PEAK)


@contextmanager
def new_session(build, tokens):
    with tempfile.TemporaryDirectory(prefix="g30-", dir="/tmp") as directory:
        home = Path(directory)
        vocab = home / "bin/granite-4.2/30b/qwen_vocab_aot.bin"
        vocab.parent.mkdir(parents=True)
        vocab.symlink_to(MODEL / vocab.name)
        env = dict(os.environ, MOIRAE_PATH=directory, MOIRAE_TMP=directory,
                   MOIRAE_GRANITE_WEIGHTS=str(WEIGHTS), MOIRAE_QWEN_MAX_GEN_TOKENS=str(tokens))
        sid = subprocess.check_output([build / "granite_session_create"], cwd=ROOT,
                                      env=env, text=True).strip()
        if not re.fullmatch(r"[0-9A-Fa-f]{16}", sid):
            raise RuntimeError(f"Unexpected session ID: {sid!r}")
        yield home / "session" / sid, env


def engine(build, session, env, kivi, prompt=None, *, suspend=False):
    args = ["--session-id", session.name]
    flags = ["--suspend-after-prefill"] if suspend else ["--shutdown-on-complete"]
    if prompt is None:
        flags.append("--resume-prefill")
    output = subprocess.Popen([build / "granite_output_frontend", *args, "--no-color"],
                              cwd=ROOT, env=env, stdout=subprocess.DEVNULL)
    backend = None
    try:
        wait_for(session / "output.sock", 30, output)
        backend = subprocess.Popen([build / "q4_k_m/granite_backend", *args, *flags],
                                   cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        mapped = None
        if prompt is not None:
            wait_for(session / "backend.sock", 180, backend)
            cache, = session.parent.parent.glob(f"moirae-kv-{session.name}-*")
            mapped = cache.stat().st_size
            if mapped != (66 * 1024 ** 3 + 32 * 1024 ** 2 if kivi else 68 * 1024 ** 3):
                raise RuntimeError(f"Unexpected Extended KV mapping: {mapped} bytes")
            subprocess.run([build / "granite_input_frontend", *args], cwd=ROOT,
                           input="\x02" + prompt + "\x03", text=True, env=env,
                           stdout=subprocess.DEVNULL, check=True, timeout=120)
        log, _ = backend.communicate(timeout=1800)
        if backend.returncode or output.wait(timeout=30):
            raise RuntimeError("Backend or output frontend failed:\n" + log)
        return log, mapped
    finally:
        for process in (backend, output):
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait(timeout=60)


def history_end(session):
    return struct.unpack_from("<Q", (session / "context.meta").read_bytes(), 32)[0]


def checkpoint_magic(path):
    with path.open("rb") as stream:
        return stream.read(8)


def clone_session(session):
    clone_id = "%016X" % int.from_bytes(os.urandom(8), "big")
    directory = session.parent / clone_id
    directory.mkdir(mode=0o700)
    library = ctypes.CDLL(None, use_errno=True)
    clone = library.clonefile
    clone.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32)
    clone.restype = ctypes.c_int
    for name in ("context.meta", "history.tokens", "attention.kv"):
        if clone(os.fsencode(session / name), os.fsencode(directory / name), 0):
            raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
    metadata = bytearray((directory / "context.meta").read_bytes())
    metadata[16:24] = int(clone_id, 16).to_bytes(8, "little")
    (directory / "context.meta").write_bytes(metadata)
    return directory


def run(build, context, tokens, kivi, weights, suspend_seconds=None):
    prompt = FILLER * (128 if context == "short" else 2974) + TASK
    length = 1452 if context == "short" else 32758
    with new_session(build, tokens) as (session, env):
        started = time.monotonic()
        wall = time.time()
        before = thermal_pressure()
        checkpoint = session / "attention.kv"
        log, mapped = engine(build, session, env, kivi, prompt, suspend=suspend_seconds is not None)
        if suspend_seconds is None:
            row = measure(log, 0, length, tokens, kivi, weights)
        else:
            saved = log
            timing = re.search(r"Saved Granite prefill checkpoint: (\d+) tokens in ([\d.]+) s", saved)
            pre = re.search(r"Pre-fill complete: (\d+) tokens from offset 0 in ([\d.]+) s", saved)
            if (not timing or not pre or int(timing[1]) != length or int(pre[1]) != length or
                    "Generation complete" in saved or history_end(session) != length or
                    any(session.parent.parent.glob(f"moirae-kv-{session.name}-*"))):
                raise RuntimeError("Invalid suspension or live temporary cache:\n" + saved)
            snapshot = dict(prefill_s=float(pre[2]), save_s=float(timing[2]),
                            checkpoint_bytes=checkpoint.stat().st_size, suspend_s=suspend_seconds,
                            thermal_after_save=thermal_pressure())
            time.sleep(suspend_seconds)
            snapshot["thermal_before_resume"] = thermal_pressure()
            restart = time.monotonic()
            restarted, _ = engine(build, session, env, kivi)
            timing = re.search(r"Restored Granite prefill checkpoint: (\d+) tokens in ([\d.]+) s", restarted)
            if (not timing or int(timing[1]) != length or
                    checkpoint_magic(checkpoint) != b"GRNTUR02"):
                raise RuntimeError("Invalid resume:\n" + restarted)
            row = measure(restarted, length, 0, tokens, kivi, weights)
            row.update(snapshot, restore_s=float(timing[2]), replayed=row["prompt"], prompt=length,
                       restart_overhead_s=time.monotonic() - restart - row["decode_s"])
            context += "-resumed"
        elapsed = time.monotonic() - started
        if abs(time.time() - wall - elapsed) > 2:
            raise RuntimeError("System sleep or a clock change interrupted this run")
        if history_end(session) != length + tokens:
            raise RuntimeError("Unexpected token history length")
        with (session / "history.tokens").open("rb") as history:
            history.seek(length * 4)
            reply = history.read(tokens * 4)
        if len(reply) != tokens * 4:
            raise RuntimeError("Truncated token history")
        return dict(row, mapped_bytes=mapped, thermal_before=before, thermal_after=thermal_pressure(),
                    context=context, elapsed_s=elapsed, reply_sha256=hashlib.sha256(reply).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "build/granite-4.2/30b-512k")
    parser.add_argument("--candidate", type=Path, default=ROOT / "build/granite-4.2/30b-512k-kivi8-g128")
    parser.add_argument("--context", choices=("short", "32k", "both"), default="both")
    parser.add_argument("--profile", choices=("baseline", "kivi", "paired"), default="paired")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--cooldown", type=int, default=60)
    parser.add_argument("--suspend-seconds", type=int,
                        help="checkpoint after prefill, exit, wait this long and resume in a new backend")
    args = parser.parse_args()
    if min(args.trials, args.tokens) < 1 or args.cooldown < 0 or (args.suspend_seconds or 0) < 0:
        parser.error("positive trials/tokens and a nonnegative cooldown are required")
    weights = weight_bytes()
    builds = {"baseline": args.baseline.resolve(), "kivi": args.candidate.resolve()}
    names = list(builds) if args.profile == "paired" else [args.profile]
    first, passed = True, True
    for context in (("short", "32k") if args.context == "both" else (args.context,)):
        results = []
        for i in range(args.trials):
            for name in (names if i % 2 == 0 else reversed(names)):
                if not first:
                    time.sleep(args.cooldown)
                first = False
                row = run(builds[name], context, args.tokens, name == "kivi", weights, args.suspend_seconds)
                results.append(row)
                print(json.dumps(dict(trial=i + 1, **row)), flush=True)
        for name in names:
            speed = statistics.median(r["effective_GB_s"] for r in results if r["profile"] == name)
            print(json.dumps(dict(context=results[0]["context"], profile=name, median_GB_s=speed,
                                  percent=100 * speed / PEAK, target_GB_s=TARGET)), flush=True)
            if name == "kivi" and speed < TARGET:
                passed = False
    if not passed:
        raise SystemExit("KIVI median below 66% of the rated bandwidth")


if __name__ == "__main__":
    main()
