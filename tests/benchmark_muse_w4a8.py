#!/usr/bin/env python3
"""Paired Muse prefill and decode across profiles: FP16 activations against W4A8.

Every run takes a fresh session through the real frontends and backend: a prompt of --tokens tokens, then
--generate tokens. Profiles alternate, each run after a cooling gap and at nominal thermal pressure. A run
during which another engine used the GPU is reported and left out of the medians. What the rest of the
machine did on the GPU (a desktop, an editor) is reported with every run as a share of its time, and is
not a reason to leave it out: it slows both profiles of a pair. Run it under `caffeinate -i`, or a machine
that goes to sleep stops the measurement.

The utilization printed is the reference metric of benchmark_muse_kivi_prefill.py: the bytes the 64x64
predecoded FP16 path would move for the same prompt, over the measured time and 614 GB/s. It compares
speeds on one scale; it is not the traffic of a W4A8 run.

A fresh backend's first prompt pays once for what later prompts do not. --followups measures short
prompts without that: one backend takes a first prompt of --first tokens (300) and then follow-up turns of
the given sizes, each size twice. A long first prompt makes them turns over a long history.

A profile can carry environment settings after a colon, which makes two variants of one build a pair:

    python3 tests/benchmark_muse_w4a8.py --profiles w4a8:MOIRAE_MUSE_FLASH=simd,w4a8
"""
import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import time

if __package__:
    from .benchmark_kivi_decode import ENGINES, prompt, sized_prompt, thermal_pressure, wait_for
    from .benchmark_muse_kivi_prefill import PEAK, reference_matrix_traffic
else:
    from benchmark_kivi_decode import ENGINES, prompt, sized_prompt, thermal_pressure, wait_for
    from benchmark_muse_kivi_prefill import PEAK, reference_matrix_traffic

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(os.environ.get("MOIRAE_PATH") or Path.home() / ".moirae").expanduser().resolve()
BASE = "muse-glimmer-1.5-30b"
PROFILES = {"fp16": BASE, "kivi": BASE + "-kivi8-g128", "w4a8": BASE + "-w4a8"}
MAKE = {"fp16": "", "kivi": "MUSE_KIVI8_G128=1 ", "w4a8": "MUSE_W4A8=1 "}
# The profiles share a vocabulary and a chat template, so one prompt serves them all.
TEMPLATE = dataclasses.replace(ENGINES["muse"], model=BASE)


def gpu_ns():
    """Accumulated GPU time of every process with a Metal client, by (name, pid)."""
    text = subprocess.run(["ioreg", "-r", "-c", "IOGPUDeviceUserClient", "-w0"],
                          capture_output=True, text=True).stdout
    totals = {}
    for block in text.split("+-o ")[1:]:
        who = re.search(r'"IOUserClientCreator" = "pid (\d+), ([^"]+)"', block)
        if who:
            key = (who[2], int(who[1]))
            totals[key] = totals.get(key, 0) + sum(
                int(value) for value in re.findall(r'"accumulatedGPUTime"=(\d+)', block))
    return totals


def others_gpu_s(before, own):
    """GPU seconds since `before` of the other inference engines, and of every other process but `own`."""
    engines = rest = 0
    for (name, pid), value in gpu_ns().items():
        if pid != own:
            spent = value - before.get((name, pid), 0)
            if re.search(r"backend|muse|qwen|granite|llama|mlx", name, re.I):
                engines += spent
            else:
                rest += spent
    return engines / 1e9, rest / 1e9


def variant(spec):
    """A profile and the environment settings after its colon: 'w4a8:NAME=VALUE:NAME=VALUE'."""
    profile, *settings = spec.split(":")
    return profile, dict(setting.split("=", 1) for setting in settings)


def run(spec, work, parts, tokens, generate, chunk):
    profile, settings = variant(spec)
    runtime = ROOT / "build" / PROFILES[profile] / "q4_k"
    environment = dict(
        os.environ, MOIRAE_PATH=str(work), MOIRAE_TMP=str(work), MOIRAE_KV_CACHE_LIMIT_BYTES="0",
        MOIRAE_MUSE_MAX_GEN_TOKENS=str(generate), MOIRAE_MUSE_CHECKPOINT="0",
        MOIRAE_MUSE_PREFILL_CHUNK=str(chunk), MOIRAE_HISTORY_CHECKPOINT_TOKENS="1048576", **settings)
    session_id = subprocess.check_output([runtime / "muse_session_create"], cwd=ROOT, env=environment,
                                         text=True).strip()
    if not re.fullmatch("[0-9A-Fa-f]{16}", session_id):
        raise RuntimeError("Invalid Muse session ID: " + repr(session_id))
    session = work / "session" / session_id
    log_path = session / "measure.log"
    output = backend = own = None
    before, others = thermal_pressure(), gpu_ns()
    began, wall_began = time.monotonic(), time.time()
    try:
        with log_path.open("wb") as log, (session / "measure.reply").open("wb") as sink:
            output = subprocess.Popen(
                [runtime / "muse_output_frontend", "--session-id", session_id, "--stream", "--no-color"],
                cwd=ROOT, env=environment, stdout=sink, stderr=log)
            wait_for(session / "output.sock", 60, output)
            backend = subprocess.Popen(
                [runtime / "muse_glimmer_backend", "--session-id", session_id, "--shutdown-on-complete"],
                cwd=ROOT, env=environment, stdout=log, stderr=log)
            wait_for(session / "backend.sock", 300, backend)
            own = backend.pid
            markers = {"control": b"\x1d", "text": b"\x1e"}
            wire = b"\x02" + b"".join(markers[kind] + value.encode() + b"\x1a" for kind, value in parts) + b"\x03"
            subprocess.run([runtime / "muse_input_frontend", "--session-id", session_id, "--raw"],
                           cwd=ROOT, env=environment, input=wire, stdout=subprocess.DEVNULL,
                           stderr=subprocess.PIPE, check=True, timeout=300)
            if backend.wait(timeout=2400) or output.wait(timeout=60):
                raise RuntimeError(log_path.read_text(errors="replace"))
    finally:
        for process in (backend, output):
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait(timeout=60)
    elapsed = time.monotonic() - began
    shared, desktop = others_gpu_s(others, own)
    after = thermal_pressure()
    if abs(time.time() - wall_began - elapsed) > 2:
        raise RuntimeError("System sleep or a wall-clock change interrupted the run")
    text = log_path.read_text(errors="replace")
    prefill = re.search(r"Prefill complete: (\d+) tokens in ([\d.]+) s", text)
    decode = re.search(r"Generation complete: (\d+) tokens in ([\d.]+) s", text)
    if not prefill or not decode or int(prefill[1]) != tokens:
        raise RuntimeError("Incomplete measurement:\n" + text)
    if ("Muse W4A8:" in text) != (profile == "w4a8") or ("KIVI-8 G128:" in text) != (profile == "kivi"):
        raise RuntimeError("The backend is not the %s profile:\n%s" % (profile, text))
    sampling = re.search(r"Sampling: ([^\n]+)", text)
    generated = int(decode[1])
    history = (session / "history.tokens").read_bytes()[tokens * 4:(tokens + generated) * 4]
    seconds = float(prefill[2])
    for name in ("history.tokens", "attention.kv"):   # a 32K session is large; keep the log
        (session / name).unlink(missing_ok=True)
    return {
        "profile": spec, "tokens": tokens, "chunk": chunk, "prefill_s": seconds,
        "prefill_tokens_s": tokens / seconds,
        "reference_utilization": reference_matrix_traffic(tokens, 64, chunk) / seconds / PEAK,
        "generated": generated,
        "decode_tokens_s": generated / float(decode[2]) if float(decode[2]) else 0.0,
        "sampling": sampling[1] if sampling else "greedy",
        "reply_sha256": hashlib.sha256(history).hexdigest()[:16],
        "thermal_before": before, "thermal_after": after, "other_engine_gpu_s": round(shared, 3),
        "desktop_gpu_share": round(desktop / elapsed, 3),
        "usable": before == 0 and after == 0 and shared < 0.01 * elapsed,
    }


def follow_ups(spec, work, sizes, first=300):
    """Prefill seconds of each follow-up turn of one warm backend, as {tokens: [seconds, seconds]}; whether
    no other engine used the GPU meanwhile; and the share of the time the rest of the machine used it."""
    profile, settings = variant(spec)
    runtime = ROOT / "build" / PROFILES[profile] / "q4_k"
    environment = dict(
        os.environ, MOIRAE_PATH=str(work), MOIRAE_TMP=str(work), MOIRAE_KV_CACHE_LIMIT_BYTES="0",
        MOIRAE_MUSE_MAX_GEN_TOKENS="4", MOIRAE_MUSE_CHECKPOINT="0", MOIRAE_HISTORY_CHECKPOINT_TOKENS="1048576",
        **settings)
    session_id = subprocess.check_output([runtime / "muse_session_create"], cwd=ROOT, env=environment,
                                         text=True).strip()
    session = work / "session" / session_id
    log_path = session / "measure.log"
    turns = [(True, first)] + [(False, size) for size in sizes for _ in range(2)]
    output = backend = None
    others = gpu_ns()
    began = time.monotonic()
    try:
        with log_path.open("wb") as log, (session / "measure.reply").open("wb") as sink:
            output = subprocess.Popen(
                [runtime / "muse_output_frontend", "--session-id", session_id, "--stream", "--no-color"],
                cwd=ROOT, env=environment, stdout=sink, stderr=log)
            wait_for(session / "output.sock", 60, output)
            backend = subprocess.Popen([runtime / "muse_glimmer_backend", "--session-id", session_id],
                                       cwd=ROOT, env=environment, stdout=log, stderr=log)
            wait_for(session / "backend.sock", 300, backend)
            markers = {"control": b"\x1d", "text": b"\x1e"}
            for index, (fresh, size) in enumerate(turns):
                parts = prompt(TEMPLATE, sized_prompt(TEMPLATE, size, fresh), fresh)
                wire = b"\x02" + b"".join(markers[kind] + value.encode() + b"\x1a" for kind, value in parts) + b"\x03"
                subprocess.run([runtime / "muse_input_frontend", "--session-id", session_id, "--raw"],
                               cwd=ROOT, env=environment, input=wire, stdout=subprocess.DEVNULL,
                               stderr=subprocess.PIPE, check=True, timeout=300)
                deadline = time.monotonic() + 2400
                while log_path.read_text(errors="replace").count("Generation complete:") <= index:
                    if backend.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError(log_path.read_text(errors="replace"))
                    time.sleep(0.05)
            shared, desktop = others_gpu_s(others, backend.pid)
            wall = time.monotonic() - began
            subprocess.run([runtime / "muse_shutdown", "--session-id", session_id], cwd=ROOT, env=environment,
                           check=True, capture_output=True, timeout=120)
            if backend.wait(timeout=600) or output.wait(timeout=60):
                raise RuntimeError(log_path.read_text(errors="replace"))
    finally:
        for process in (backend, output):
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait(timeout=60)
    text = log_path.read_text(errors="replace")
    if ("Muse W4A8:" in text) != (profile == "w4a8") or ("KIVI-8 G128:" in text) != (profile == "kivi"):
        raise RuntimeError("The backend is not the %s profile:\n%s" % (profile, text))
    measured = [(int(count), float(seconds))
                for count, seconds in re.findall(r"Prefill complete: (\d+) tokens in ([\d.]+) s", text)]
    if [count for count, _ in measured] != [size for _, size in turns]:
        raise RuntimeError("Unexpected turns:\n" + text)
    seconds = {size: [] for size in sizes}
    for count, elapsed in measured[1:]:
        seconds[count].append(elapsed)
    return seconds, shared < 0.01 * wall, desktop / wall


def cool(seconds):
    time.sleep(seconds)
    deadline = time.monotonic() + 600
    while thermal_pressure() != 0:
        if time.monotonic() >= deadline:
            raise RuntimeError("Thermal pressure did not return to nominal")
        time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", default="fp16,w4a8", help="comma-separated: " + ", ".join(PROFILES))
    parser.add_argument("--tokens", type=int, default=32768)
    parser.add_argument("--generate", type=int, default=1)
    parser.add_argument("--chunk", type=int, default=4096)
    parser.add_argument("--trials", type=int, default=3, help="usable runs wanted from each profile")
    parser.add_argument("--attempts", type=int, default=0, help="runs allowed a profile (default: twice the trials)")
    parser.add_argument("--cooldown", type=float, default=120)
    parser.add_argument("--followups", help="comma-separated follow-up sizes for a warm backend, e.g. 128,512,2048")
    parser.add_argument("--first", type=int, default=300, help="tokens of the prompt before the follow-ups")
    args = parser.parse_args()
    profiles = args.profiles.split(",")
    if len(set(profiles)) != len(profiles) or any(variant(spec)[0] not in PROFILES for spec in profiles):
        parser.error("unknown or repeated profile in " + args.profiles)
    if min(args.tokens, args.generate, args.trials) < 1 or args.cooldown < 0:
        parser.error("tokens, generate and trials must be positive; cooldown nonnegative")
    for profile in {variant(spec)[0] for spec in profiles}:
        if not (ROOT / "build" / PROFILES[profile] / "q4_k/muse_glimmer_backend").exists():
            raise SystemExit("build it first: make %smuse_all" % MAKE[profile])
    attempts = args.attempts or 2 * args.trials
    if args.followups:
        sizes = [int(size) for size in args.followups.split(",")]
        collected = {profile: {size: [] for size in sizes} for profile in profiles}
        with tempfile.TemporaryDirectory(prefix="muse-w4a8-", dir="/tmp") as directory:
            work = Path(directory)
            (work / "bin").symlink_to(ASSETS / "bin", target_is_directory=True)
            for trial in range(args.trials):
                for profile in profiles if trial % 2 == 0 else reversed(profiles):
                    cool(args.cooldown)
                    seconds, usable, desktop = follow_ups(profile, work, sizes, args.first)
                    usable = usable and thermal_pressure() == 0
                    print(json.dumps({"trial": trial + 1, "profile": profile, "usable": usable,
                                      "desktop_gpu_share": round(desktop, 3),
                                      "prefill_s": {str(size): values for size, values in seconds.items()}}),
                          flush=True)
                    if usable:
                        for size, values in seconds.items():
                            collected[profile][size] += values
        for profile in profiles:
            for size in sizes:
                if not collected[profile][size]:
                    raise SystemExit("%s: no usable run" % profile)
                median = statistics.median(collected[profile][size])
                print(json.dumps({"phase": "median", "profile": profile, "first_tokens": args.first,
                                  "followup_tokens": size,
                                  "turns": len(collected[profile][size]), "prefill_s": median,
                                  "prefill_tokens_s": size / median}), flush=True)
        return
    parts = prompt(TEMPLATE, sized_prompt(TEMPLATE, args.tokens, True), True)
    rows = {profile: [] for profile in profiles}
    with tempfile.TemporaryDirectory(prefix="muse-w4a8-", dir="/tmp") as directory:
        work = Path(directory)
        (work / "bin").symlink_to(ASSETS / "bin", target_is_directory=True)
        for attempt in range(attempts):
            wanted = [profile for profile in profiles if len(rows[profile]) < args.trials]
            if not wanted:
                break
            for profile in wanted if attempt % 2 == 0 else reversed(wanted):
                cool(args.cooldown)
                row = run(profile, work, parts, args.tokens, args.generate, args.chunk)
                print(json.dumps(dict(attempt=attempt + 1, **row)), flush=True)
                if row["usable"]:
                    rows[profile].append(row)
    medians = {}
    for profile, selected in rows.items():
        if len(selected) < args.trials:
            raise SystemExit("%s: only %d of %d runs were usable" % (profile, len(selected), args.trials))
        seconds = statistics.median(row["prefill_s"] for row in selected)
        medians[profile] = seconds
        print(json.dumps({
            "phase": "median", "profile": profile, "tokens": args.tokens, "trials": len(selected),
            "prefill_s": seconds, "prefill_tokens_s": args.tokens / seconds,
            "reference_utilization": statistics.median(row["reference_utilization"] for row in selected),
            "decode_tokens_s": statistics.median(row["decode_tokens_s"] for row in selected),
            "desktop_gpu_share": statistics.median(row["desktop_gpu_share"] for row in selected),
            "replies": sorted({row["reply_sha256"] for row in selected}),
            "sampling": sorted({row["sampling"] for row in selected}),
        }), flush=True)
    if len(profiles) == 2:
        print(json.dumps({"phase": "ratio", "first": profiles[0], "second": profiles[1],
                          "prefill_speedup_of_second": medians[profiles[0]] / medians[profiles[1]]}), flush=True)


if __name__ == "__main__":
    main()
