#!/usr/bin/env python3
"""Paired Muse KIVI prefill measurements using the 64x64 reference traffic."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time

if __package__:
    from .benchmark_kivi_decode import ENGINES, prompt, sized_prompt, thermal_pressure, wait_for
else:
    from benchmark_kivi_decode import ENGINES, prompt, sized_prompt, thermal_pressure, wait_for


ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(
    os.environ.get("MOIRAE_PATH") or Path.home() / ".moirae"
).expanduser().resolve()
ENGINE = ENGINES["muse"]
RUNTIME = ROOT / "build" / ENGINE.runtime
WEIGHTS = ASSETS / "bin" / ENGINE.family / ENGINE.weights
PEAK = 614e9
TARGET = 0.75 * PEAK


def projection_payloads(path):
    with path.open("rb") as stream:
        magic, version, count, _, total, _ = struct.unpack("<4sIIIQQ", stream.read(32))
        if magic != b"AOTW" or version != 1 or total != path.stat().st_size:
            raise ValueError("Invalid AOT weights: " + str(path))
        entries = [
            struct.unpack("<40sIIQQ", stream.read(64)) for _ in range(count)
        ]
    packed = 0
    expanded = 0
    for raw_name, weight_type, _, _, size in entries:
        name = raw_name.rstrip(b"\0")
        if not name.startswith(b"blk.") or weight_type not in (12, 14):
            continue
        block_bytes = 144 if weight_type == 12 else 210
        packed += size
        expanded += size // block_bytes * 256 * 2
    if not packed or not expanded:
        raise ValueError("No Muse Q4_K decoder projections in " + str(path))
    return packed, expanded


PACKED_PROJECTIONS, EXPANDED_PROJECTIONS = projection_payloads(WEIGHTS)


def reference_matrix_traffic(tokens, token_tile, chunk):
    """Modeled Q4 read + FP16 scratch write/read traffic, excluding cache and activations."""
    total = 0
    for first in range(0, tokens, chunk):
        rows = min(chunk, tokens - first)
        if rows >= 256:
            total += PACKED_PROJECTIONS + EXPANDED_PROJECTIONS
            total += EXPANDED_PROJECTIONS * ((rows + token_tile - 1) // token_tile)
        elif rows >= 64:
            total += PACKED_PROJECTIONS * ((rows + 127) // 128)
        else:
            total += PACKED_PROJECTIONS * ((rows + 31) // 32)
    return total


def fresh_session(work, environment):
    session_id = subprocess.check_output(
        [RUNTIME / (ENGINE.prefix + "_session_create")],
        cwd=ROOT,
        env=environment,
        text=True,
    ).strip()
    if not re.fullmatch("[0-9A-Fa-f]{16}", session_id):
        raise RuntimeError("Invalid Muse session ID: " + repr(session_id))
    return work / "session" / session_id, session_id


def run(work, tokens, tile, chunk):
    environment = dict(
        os.environ,
        MOIRAE_PATH=str(work),
        MOIRAE_TMP=str(work),
        MOIRAE_KV_CACHE_LIMIT_BYTES="0",
        MOIRAE_QWEN_MAX_GEN_TOKENS="1",
        MOIRAE_MUSE_CHECKPOINT="0",
        MOIRAE_MUSE_PREFILL_CHUNK=str(chunk),
        MOIRAE_HISTORY_CHECKPOINT_TOKENS="1048576",
        MOIRAE_QWEN_F16_PREFILL_TILE=tile,
    )
    session, session_id = fresh_session(work, environment)
    parts = prompt(ENGINE, sized_prompt(ENGINE, tokens, True), True)
    log_path = session / "prefill.log"
    output = backend = None
    before = thermal_pressure()
    began = time.monotonic()
    wall_began = time.time()
    reply = session / "prefill.reply"
    try:
        with log_path.open("wb") as log, reply.open("wb") as sink:
            output = subprocess.Popen(
                [
                    RUNTIME / (ENGINE.prefix + "_output_frontend"),
                    "--session-id",
                    session_id,
                    "--stream",
                    "--no-color",
                ],
                cwd=ROOT,
                env=environment,
                stdout=sink,
                stderr=log,
            )
            wait_for(session / "output.sock", 60, output)
            backend = subprocess.Popen(
                [
                    RUNTIME / ENGINE.backend,
                    "--session-id",
                    session_id,
                    "--shutdown-on-complete",
                ],
                cwd=ROOT,
                env=environment,
                stdout=log,
                stderr=log,
            )
            wait_for(session / "backend.sock", 300, backend)
            markers = {"control": b"\x1d", "text": b"\x1e"}
            wire = b"\x02" + b"".join(
                markers[kind] + value.encode() + b"\x1a" for kind, value in parts
            ) + b"\x03"
            subprocess.run(
                [
                    RUNTIME / (ENGINE.prefix + "_input_frontend"),
                    "--session-id",
                    session_id,
                    "--raw",
                ],
                cwd=ROOT,
                env=environment,
                input=wire,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                check=True,
                timeout=300,
            )
            if backend.wait(timeout=2400) or output.wait(timeout=60):
                raise RuntimeError(log_path.read_text(errors="replace"))
    finally:
        for process in (backend, output):
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait(timeout=60)
    elapsed = time.monotonic() - began
    after = thermal_pressure()
    if abs(time.time() - wall_began - elapsed) > 2:
        raise RuntimeError("System sleep or a wall-clock change interrupted the run")
    text = log_path.read_text(errors="replace")
    if "Sampling: temperature" in text:
        raise RuntimeError("Build the Muse KIVI backend with SAMPLING=-DMOIRAE_TEMPERATURE=0")
    prefill = re.search(r"Prefill complete: (\d+) tokens in ([\d.]+) s", text)
    dispatch = re.search(r"Batched GEMM dispatch: ([^\n]+)", text)
    if not prefill or not dispatch or int(prefill[1]) != tokens:
        raise RuntimeError("Incomplete measurement:\n" + text)
    expected = "128x32" if tile == "128x32" else "64x64"
    if expected not in dispatch[1]:
        raise RuntimeError("Unexpected GEMM tile: " + dispatch[1] + "\n" + text)
    history = (session / "history.tokens").read_bytes()
    token_bytes = history[-4:]
    if len(token_bytes) != 4:
        raise RuntimeError("The reply token is missing")
    return {
        "tile": tile,
        "chunk": chunk,
        "tokens": tokens,
        "prefill_s": float(prefill[2]),
        "tokens_s": tokens / float(prefill[2]),
        "thermal_before": before,
        "thermal_after": after,
        "wall_s": elapsed,
        "token_sha256": hashlib.sha256(token_bytes).hexdigest(),
        "dispatch": dispatch[1],
        "reference_traffic_bytes": reference_matrix_traffic(tokens, 64, chunk),
        "candidate_traffic_bytes": reference_matrix_traffic(
            tokens, 128 if tile == "128x32" else 64, chunk
        ),
    }


def wait_cool(seconds):
    time.sleep(seconds)
    deadline = time.monotonic() + 300
    while thermal_pressure() != 0:
        if time.monotonic() >= deadline:
            raise RuntimeError("Thermal pressure did not return to nominal")
        time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=32768)
    parser.add_argument("--chunk", type=int, choices=(2048, 4096), default=4096)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--cooldown", type=float, default=60)
    parser.add_argument(
        "--tiles",
        choices=("64x64", "128x32", "both"),
        default="both",
    )
    parser.add_argument(
        "--require-75",
        action="store_true",
        help="fail unless the 128x32 reference-equivalent median reaches 75%",
    )
    args = parser.parse_args()
    if args.tokens < 1 or args.trials < 1 or args.cooldown < 0:
        parser.error("tokens and trials must be positive; cooldown must be nonnegative")
    tiles = ("64x64", "128x32") if args.tiles == "both" else (args.tiles,)
    with tempfile.TemporaryDirectory(prefix="muse-prefill-", dir="/tmp") as directory:
        work = Path(directory)
        (work / "bin").symlink_to(ASSETS / "bin", target_is_directory=True)
        rows = {tile: [] for tile in tiles}
        wait_cool(args.cooldown)
        first = True
        for trial in range(args.trials):
            for tile in tiles if trial % 2 == 0 else reversed(tiles):
                if not first:
                    wait_cool(args.cooldown)
                first = False
                row = run(work, args.tokens, tile, args.chunk)
                if row["thermal_before"] != 0 or row["thermal_after"] != 0:
                    raise RuntimeError("Thermal pressure changed during a run: " + repr(row))
                rows[tile].append(row)
                print(json.dumps(dict(trial=trial + 1, **row)), flush=True)
        medians = {}
        hashes = {}
        for tile, selected in rows.items():
            seconds = statistics.median(row["prefill_s"] for row in selected)
            equivalent = (
                statistics.median(row["reference_traffic_bytes"] for row in selected)
                / seconds
            )
            actual = (
                statistics.median(row["candidate_traffic_bytes"] for row in selected)
                / seconds
            )
            hashes[tile] = {row["token_sha256"] for row in selected}
            medians[tile] = equivalent
            print(
                json.dumps(
                    {
                        "phase": "median",
                        "tile": tile,
                        "chunk": args.chunk,
                        "tokens": args.tokens,
                        "trials": args.trials,
                        "prefill_s": seconds,
                        "tokens_s": args.tokens / seconds,
                        "reference_equivalent_GB_s": equivalent / 1e9,
                        "reference_equivalent_utilization": equivalent / PEAK,
                        "modeled_path_GB_s": actual / 1e9,
                        "meets_75_percent": equivalent >= TARGET,
                    }
                ),
                flush=True,
            )
        if len(hashes) == 2 and hashes["64x64"] != hashes["128x32"]:
            raise SystemExit("The tile variants produced different reply tokens")
        if args.require_75 and medians.get("128x32", 0) < TARGET:
            raise SystemExit("The 128x32 prefill median is below 75% of 614 GB/s")


if __name__ == "__main__":
    main()
