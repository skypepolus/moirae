#!/usr/bin/env python3
"""Paired Qwen3.8 YaRN FP16/KIVI cache measurements on private APFS-cloned sessions."""
import argparse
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
    from .benchmark_granite_kivi import thermal_pressure
    from .test_greedy_oracle import wait_for
else:
    from benchmark_granite_kivi import thermal_pressure
    from test_greedy_oracle import wait_for

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(os.environ.get("MOIRAE_PATH") or Path.home() / ".moirae").expanduser().resolve()
FAMILY = ASSETS / "bin/qwen3.8-27b"
PROFILES = ("qwen3.8-27b-512k", "qwen3.8-27b-512k-kivi8-g128")
FILLER = "The depot has boxes, shelves, loading bays, and a delivery schedule.\n"
REPORT = "Write a detailed 1,000-word report about organizing a depot. Continue in complete paragraphs."
RECALL = "What is the code word for depot 17? Reply with just the code word."


def prompt(text, fresh):
    def control(token):
        return b"\x1d" + token.encode() + b"\x1a"

    def words(value):
        return b"\x1e" + value.encode() + b"\x1a"

    opening = (control("<|im_start|>") + words("system\nAnswer the request directly.") +
               control("<|im_end|>") + words("\n")) if fresh else control("<|im_end|>") + words("\n")
    return (b"\x02" + opening + control("<|im_start|>") + words("user\n" + text) +
            control("<|im_end|>") + words("\n") + control("<|im_start|>") + words("assistant\n") +
            control("<think>") + words("\n\n") + control("</think>") + words("\n\n") + b"\x03")


def history(session):
    end = struct.unpack_from("<Q", (session / "context.meta").read_bytes(), 32)[0]
    with (session / "history.tokens").open("rb") as stream:
        return stream.read(end * 4)


def clone_session(source):
    identifier = os.urandom(8).hex().upper()
    target = source.parent / identifier
    target.mkdir(mode=0o700)
    clone = ctypes.CDLL(None, use_errno=True).clonefile
    clone.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32)
    clone.restype = ctypes.c_int
    for name in ("history.tokens", "context.meta", "attention.kv", "mamba.state"):
        if clone(os.fsencode(source / name), os.fsencode(target / name), 0):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
    with (target / "context.meta").open("r+b") as metadata:
        metadata.seek(16)
        metadata.write(struct.pack("<Q", int(identifier, 16)))
    return target


def run(build, session, env, text, fresh, tokens):
    env = dict(env, MOIRAE_QWEN_MAX_GEN_TOKENS=str(tokens))
    log, reply = session / "measure.log", session / "measure.reply"
    backend = output = None
    thermal_before = thermal_pressure()
    started = time.monotonic()
    try:
        with log.open("wb") as info, reply.open("wb") as sink:
            output = subprocess.Popen(
                [build / "qwen3_5_output_frontend", "--session-id", session.name, "--stream", "--no-color"],
                cwd=ROOT, env=env, stdout=sink, stderr=info)
            wait_for(session / "output.sock", 30, output)
            backend = subprocess.Popen(
                [build / "qwen3_5_backend", "--session-id", session.name, "--shutdown-on-complete"],
                cwd=ROOT, env=env, stdout=info, stderr=info)
            wait_for(session / "backend.sock", 180, backend)
            subprocess.run([build / "qwen3_5_input_frontend", "--session-id", session.name, "--raw"],
                           input=prompt(text, fresh), env=env, cwd=ROOT,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True, timeout=120)
            if backend.wait(timeout=2400) or output.wait(timeout=30):
                raise RuntimeError(log.read_text(errors="replace"))
    finally:
        for process in (backend, output):
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait(timeout=60)
    elapsed = time.monotonic() - started
    content = log.read_text()
    if "Sampling: temperature" in content:
        raise RuntimeError("Build both profiles with SAMPLING=-DMOIRAE_TEMPERATURE=0")
    prefill = re.search(r"Pre-fill complete: (\d+) tokens.*?in ([\d.]+) s", content)
    decode = re.search(r"Generation complete: (\d+) tokens in ([\d.]+) s .*?context: (\d+)/(\d+)", content)
    if prefill is None or decode is None or int(decode[4]) != 524288:
        raise RuntimeError("Incomplete measurement:\n" + content)
    if not fresh and "Resumed from a saved state" not in content:
        raise RuntimeError("The checkpoint did not resume:\n" + content)
    packed = re.search(r"Qwen KIVI-8 G128: (\d+) bytes", content)
    if bool(packed) != build.parent.name.endswith("-kivi8-g128"):
        raise RuntimeError("Unexpected cache profile:\n" + content)
    token_bytes = history(session)
    if len(token_bytes) != int(decode[3]) * 4:
        raise RuntimeError("Saved token history does not match the reported context")
    wire = reply.read_bytes()
    words = b"".join(re.findall(rb"\x1e([^\x1a]*)\x1a", wire)).decode("utf-8", errors="replace")
    return dict(prompt_tokens=int(prefill[1]), prefill_s=float(prefill[2]),
                generated=int(decode[1]), decode_s=float(decode[2]),
                tokens_s=int(decode[1]) / float(decode[2]), context=int(decode[3]),
                wall_s=elapsed, text=words, thermal_before=thermal_before, thermal_after=thermal_pressure(),
                kv_bytes=int(packed[1]) if packed else 524288 * 16 * 1024 * 4,
                token_sha256=hashlib.sha256(token_bytes[-int(decode[1]) * 4:]).hexdigest(),
                checkpoint_bytes=sum((session / name).stat().st_size for name in ("attention.kv", "mamba.state")),
                checkpoint_allocated=sum((session / name).stat().st_blocks * 512 for name in ("attention.kv", "mamba.state")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", nargs="+", type=int, default=[508, 2044],
                        help="filler-line counts; measured token counts are reported")
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--cooldown", type=float, default=60)
    args = parser.parse_args()
    if args.trials < 1 or args.tokens < 1 or args.cooldown < 0 or min(args.repetitions) < 1:
        parser.error("counts must be positive and cooldown nonnegative")
    with tempfile.TemporaryDirectory(prefix="qk-bench-", dir="/tmp") as directory:
        root = Path(directory)
        (root / "bin").mkdir()
        (root / "bin/qwen3.8-27b").symlink_to(FAMILY)
        env = dict(os.environ, MOIRAE_PATH=directory, MOIRAE_TMP=directory,
                   MOIRAE_QWEN3_5_WEIGHTS=str(FAMILY / "q4_k_m/qwen3_5_weights_aot.bin"),
                   MOIRAE_QWEN_CHECKPOINT="1", MOIRAE_HISTORY_CHECKPOINT_TOKENS="1",
                   MOIRAE_KV_CACHE_LIMIT_BYTES="0")
        for repetitions in args.repetitions:
            seeds, rows = {}, {profile: [] for profile in PROFILES}
            text = ("The code word for depot 17 is cobalt.\n" + FILLER * repetitions +
                    "\nKeep the notes for later questions. Reply only OK.")
            for profile in PROFILES:
                build = ROOT / "build" / profile / "q4_k_m"
                sid = subprocess.check_output([build / "qwen3_5_session_create"],
                                              env=env, cwd=ROOT, text=True).strip()
                seeds[profile] = root / "session" / sid
                result = run(build, seeds[profile], env, text, True, 4)
                print(json.dumps(dict(profile=profile, phase="prime", **result)), flush=True)
            if history(seeds[PROFILES[0]]) != history(seeds[PROFILES[1]]):
                raise RuntimeError("The primed FP16 and KIVI token histories differ")
            for trial in range(args.trials):
                for profile in PROFILES[::1 if trial % 2 == 0 else -1]:
                    time.sleep(args.cooldown)
                    session = clone_session(seeds[profile])
                    result = run(ROOT / "build" / profile / "q4_k_m", session, env, REPORT, False, args.tokens)
                    if result["generated"] != args.tokens:
                        raise RuntimeError("The report ended before its measurement cap")
                    rows[profile].append(result)
                    print(json.dumps(dict(profile=profile, phase="decode", trial=trial, **result)), flush=True)
                    shutil.rmtree(session)
            for profile in PROFILES:
                session = clone_session(seeds[profile])
                result = run(ROOT / "build" / profile / "q4_k_m", session, env, RECALL, False, 16)
                if result["text"].strip().lower() != "cobalt":
                    raise RuntimeError("Recall failed: " + repr(result))
                print(json.dumps(dict(profile=profile, phase="recall", **result)), flush=True)
                print(json.dumps(dict(profile=profile, phase="median",
                                      seed_tokens=len(history(seeds[profile])) // 4,
                                      tokens_s=statistics.median(row["tokens_s"] for row in rows[profile]))), flush=True)
            print(json.dumps(dict(
                phase="agreement", seed_tokens=len(history(seeds[PROFILES[0]])) // 4,
                matching_trials=sum(a["token_sha256"] == b["token_sha256"]
                                    for a, b in zip(rows[PROFILES[0]], rows[PROFILES[1]])),
                trials=args.trials, tokens_per_trial=args.tokens)), flush=True)


if __name__ == "__main__":
    main()
