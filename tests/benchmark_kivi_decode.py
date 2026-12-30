#!/usr/bin/env python3
"""Matched cooled KIVI decode: prime once, then resume private APFS clones."""
import argparse
import ctypes
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import struct
import subprocess
import sys
import time

if __package__:
    from .benchmark_granite_kivi import kivi_cache_bytes, thermal_pressure
    from .test_greedy_oracle import wait_for
else:
    from benchmark_granite_kivi import kivi_cache_bytes, thermal_pressure
    from test_greedy_oracle import wait_for

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "moirai"))
from moirai.chat_templates import continuation_segments, render_segments  # noqa: E402

ASSETS = Path(os.environ.get("MOIRAE_PATH") or Path.home() / ".moirae").expanduser().resolve()
FILLER = "The depot has boxes, shelves, loading bays, and a delivery schedule.\n"
REPORT = "Write a detailed 1,000-word report about organizing a depot. Continue in complete paragraphs."
PEAK = 614e9


@dataclass(frozen=True)
class Engine:
    model: str
    runtime: str
    prefix: str
    backend: str
    family: str
    weights: str
    vocabulary: str
    vocab_size: int
    layers: int
    width: int
    fixed_reads: int
    limit: int
    restored: str


ENGINES = {
    "granite": Engine(
        "granite-4.2-30b-512k-kivi8-g128", "granite-4.2/30b-512k-kivi8-g128",
        "granite", "q4_k_m/granite_backend", "granite-4.2/30b",
        "q4_k_m/qwen_weights_aot.bin", "qwen_vocab_aot.bin", 100352, 64, 1024,
        0, 524288, "Restored Granite completed-turn checkpoint:"),
    "muse": Engine(
        "muse-glimmer-1.5-30b-kivi8-g128", "muse-glimmer-1.5-30b-kivi8-g128/q4_k",
        "muse", "muse_glimmer_backend", "muse-glimmer-1.5-30b",
        "q4_k/muse_glimmer_weights_aot.bin", "muse_vocab_aot.bin", 202048, 13, 256,
        39 * 2048 * 256 * 4, 1048576, "Resumed Muse K/V checkpoint at"),
    "qwen": Engine(
        "qwen3.8-27b-512k-kivi8-g128", "qwen3.8-27b-512k-kivi8-g128/q4_k_m",
        "qwen3_5", "qwen3_5_backend", "qwen3.8-27b",
        "q4_k_m/qwen3_5_weights_aot.bin", "qwen_vocab_aot.bin", 248320, 16, 1024,
        48 * (48 * 128 * 128 * 4 + 10240 * 3 * 4), 524288, "Resumed from a saved state"),
}


def prompt(engine, text, fresh):
    parts = (render_segments(engine.model, [("system", "Answer the request directly."), ("user", text)],
                             thinking=False) if fresh else
             continuation_segments(engine.model, text, thinking=False))
    if not parts:
        raise RuntimeError("Missing chat template for " + engine.model)
    return parts


def token_count(engine, parts):
    records = [value.encode() + b"\0" for kind, value in parts if kind == "text"]
    result = subprocess.run(
        [ROOT / "build/bpe_tokenize_cli", ASSETS / "bin" / engine.family / engine.vocabulary],
        input=b"".join(records), capture_output=True, check=True, timeout=60)
    lines = result.stdout.decode().splitlines()
    if len(lines) != len(records) or any(line == "ERROR" for line in lines):
        raise RuntimeError("AOT tokenization failed: " + repr(result.stdout))
    return sum(len(line.split()) for line in lines) + sum(kind == "control" for kind, _ in parts)


def sized_prompt(engine, count, fresh):
    def render(repeats, padding=0):
        opening = "The code word for depot 17 is cobalt.\n" if fresh else "Additional depot notes:\n"
        ending = "Keep the notes for later questions. Reply only OK." if fresh else REPORT
        return opening + FILLER * repeats + "Additional notes: notes" + " notes" * padding + ".\n" + ending

    def length(repeats, padding=0):
        return token_count(engine, prompt(engine, render(repeats, padding), fresh))

    base = length(0)
    stride = length(10) - base
    if count < base or stride <= 0:
        raise ValueError("Context is too small for this model's prompt")
    repeats = (count - base) * 10 // stride
    while repeats and length(repeats) > count:
        repeats -= 1
    remaining = count - length(repeats)
    if length(repeats, remaining) != count:
        raise RuntimeError("Padding is not one token per word for " + engine.model)
    return render(repeats, remaining)


def history(session):
    end = struct.unpack_from("<Q", (session / "context.meta").read_bytes(), 32)[0]
    with (session / "history.tokens").open("rb") as stream:
        data = stream.read(end * 4)
    if len(data) != end * 4:
        raise RuntimeError("Truncated token history")
    return data


def clone_session(source, engine):
    target = source.parent / os.urandom(8).hex().upper()
    target.mkdir(mode=0o700)
    clone = ctypes.CDLL(None, use_errno=True).clonefile
    clone.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32)
    clone.restype = ctypes.c_int
    names = ["history.tokens", "context.meta", "attention.kv"]
    if engine.prefix != "granite":
        names.append("mamba.state")
    for name in names:
        if clone(os.fsencode(source / name), os.fsencode(target / name), 0):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), str(source / name))
    with (target / "context.meta").open("r+b") as metadata:
        metadata.seek(16)
        metadata.write(struct.pack("<Q", int(target.name, 16)))
    return target


def active_weights(engine):
    path = ASSETS / "bin" / engine.family / engine.weights
    with path.open("rb") as stream:
        magic, version, count, _, total, _ = struct.unpack("<4sIIIQQ", stream.read(32))
        if magic != b"AOTW" or version != 1 or total != path.stat().st_size:
            raise ValueError("Invalid AOT weights: " + str(path))
        entries = [struct.unpack("<40sIIQQ", stream.read(64)) for _ in range(count)]
    sizes = {entry[0].rstrip(b"\0"): entry[-1] for entry in entries}
    embedding = sizes.pop(b"token_embd.weight")
    return sum(sizes.values()) + embedding // engine.vocab_size


def run(engine, runtime, session, work, parts, fresh, tokens):
    env = dict(os.environ, MOIRAE_PATH=str(work), MOIRAE_TMP=str(work),
               MOIRAE_KV_CACHE_LIMIT_BYTES="0", MOIRAE_QWEN_MAX_GEN_TOKENS=str(tokens),
               MOIRAE_QWEN_CHECKPOINT="1", MOIRAE_MUSE_CHECKPOINT="1",
               MOIRAE_HISTORY_CHECKPOINT_TOKENS="1" if fresh else "1048576")
    before = thermal_pressure()
    backend = output = None
    log, reply = session / "measure.log", session / "measure.reply"
    try:
        with log.open("wb") as info, reply.open("wb") as sink:
            output = subprocess.Popen(
                [runtime / (engine.prefix + "_output_frontend"), "--session-id", session.name,
                 "--stream", "--no-color"], env=env, cwd=ROOT, stdout=sink, stderr=info)
            wait_for(session / "output.sock", 60, output)
            backend = subprocess.Popen(
                [runtime / engine.backend, "--session-id", session.name, "--shutdown-on-complete"],
                env=env, cwd=ROOT, stdout=info, stderr=info)
            wait_for(session / "backend.sock", 180, backend)
            markers = {"control": b"\x1d", "text": b"\x1e"}
            wire = b"\x02" + b"".join(markers[kind] + value.encode() + b"\x1a"
                                      for kind, value in parts) + b"\x03"
            subprocess.run([runtime / (engine.prefix + "_input_frontend"), "--session-id", session.name, "--raw"],
                           input=wire, env=env, cwd=ROOT, stdout=subprocess.DEVNULL,
                           stderr=subprocess.PIPE, check=True, timeout=120)
            if backend.wait(timeout=2400) or output.wait(timeout=30):
                raise RuntimeError(log.read_text(errors="replace"))
    finally:
        for process in (backend, output):
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait(timeout=60)
    after = thermal_pressure()
    content = log.read_text()
    if "KIVI-8 G128:" not in content:
        raise RuntimeError("This is not the KIVI cache profile:\n" + content)
    decode = re.search(r"Generation complete: (\d+) tokens in ([\d.]+) s .*?context:? (\d+)/(\d+)", content)
    sampling = re.search(r"Sampling: ([^\n]+)", content)
    if not sampling or not re.search(r"temperature 1,.*seed 21\.", sampling[1]):
        raise RuntimeError("Rebuild with normal sampling and SAMPLING=-DMOIRAE_SEED=21:\n" + content)
    if not decode or int(decode[4]) != engine.limit:
        raise RuntimeError("Incomplete measurement or wrong capacity:\n" + content)
    generated = int(decode[1])
    if not 1 <= generated <= tokens or (not fresh and generated != tokens):
        raise RuntimeError("Unexpected generated token count:\n" + content)
    if not fresh and engine.restored not in content:
        raise RuntimeError("The engine replayed instead of restoring:\n" + content)
    saved = history(session)
    end = int(decode[3])
    if len(saved) != end * 4:
        raise RuntimeError("History and reported context disagree")
    seconds = float(decode[2])
    rate = generated / seconds
    previous = end - generated
    weights = active_weights(engine)
    cache = sum(kivi_cache_bytes(previous + i, engine.layers, engine.width)
                for i in range(generated)) / generated
    bandwidth = (weights + engine.fixed_reads + cache) * rate
    text = b"".join(re.findall(rb"\x1e([^\x1a]*)\x1a", reply.read_bytes())).decode(errors="replace")
    if not fresh and not text.strip():
        raise RuntimeError("The frontend did not stream any reply text:\n" + content)
    return dict(context=previous, generated=generated, decode_s=seconds, tokens_s=rate,
                weight_bytes=weights, fixed_read_bytes=engine.fixed_reads, mean_cache_bytes=cache,
                useful_GB_s=bandwidth / 1e9, utilization=bandwidth / PEAK,
                thermal_before=before, thermal_after=after, sampling=sampling[1],
                token_sha256=hashlib.sha256(saved[-generated * 4:]).hexdigest(), text=text)


def cool(seconds):
    time.sleep(seconds)
    deadline = time.monotonic() + 300
    while thermal_pressure() != 0:
        if time.monotonic() >= deadline:
            raise RuntimeError("Thermal pressure did not return to nominal")
        time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=ENGINES, required=True)
    parser.add_argument("--work", type=Path, required=True, help="private scratch root, retained between invocations")
    parser.add_argument("--runtime", type=Path, help="candidate runtime directory; defaults to the repository build")
    parser.add_argument("--reference", type=Path, help="optional preserved runtime, alternated with the candidate")
    parser.add_argument("--prepare", action="store_true", help="create the reusable primed session")
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--cooldown", type=float, default=60)
    args = parser.parse_args()
    engine = ENGINES[args.engine]
    if min(args.context, args.tokens, args.trials) < 1 or args.cooldown < 0 or args.context + args.tokens >= engine.limit:
        parser.error("counts must be positive, within capacity, and cooldown nonnegative")
    work = args.work.resolve()
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    assets = work / "bin"
    if not assets.exists():
        assets.symlink_to(ASSETS / "bin")
    if not assets.is_symlink() or assets.resolve() != (ASSETS / "bin").resolve():
        parser.error("--work must be a private benchmark root, not an installation")
    runtime = args.runtime.resolve() if args.runtime else ROOT / "build" / engine.runtime
    state = work / (args.engine + ".json")
    if args.prepare:
        if state.exists():
            parser.error("this engine already has a primed session in --work")
        parts = prompt(engine, sized_prompt(engine, args.context - 256, True), True)
        env = dict(os.environ, MOIRAE_PATH=str(work), MOIRAE_TMP=str(work))
        sid = subprocess.check_output([runtime / (engine.prefix + "_session_create")],
                                      env=env, cwd=ROOT, text=True).strip()
        if not re.fullmatch("[0-9A-Fa-f]{16}", sid):
            raise RuntimeError("Invalid session ID: " + repr(sid))
        session = work / "session" / sid
        result = run(engine, runtime, session, work, parts, True, 16)
        added = args.context - result["context"] - result["generated"]
        text = sized_prompt(engine, added, False)
        if result["context"] + result["generated"] + token_count(engine, prompt(engine, text, False)) != args.context:
            raise RuntimeError("Primed history does not reach the requested decode context")
        state.write_text(json.dumps(dict(session=sid, context=args.context, followup_tokens=added, followup=text)) + "\n")
        print(json.dumps(dict(engine=args.engine, phase="prime", **result)), flush=True)
        return
    metadata = json.loads(state.read_text())
    followup = prompt(engine, metadata["followup"], False)
    added = token_count(engine, followup)
    if (metadata["context"], metadata["followup_tokens"]) != (args.context, added):
        parser.error("the saved benchmark context or prompt differs")
    if not re.fullmatch("[0-9A-Fa-f]{16}", metadata["session"]):
        raise RuntimeError("Invalid saved session ID")
    source = work / "session" / metadata["session"]
    variants = [("candidate", runtime)]
    if args.reference:
        variants.insert(0, ("reference", args.reference.resolve()))
    results = {name: [] for name, _ in variants}
    for trial in range(args.trials):
        for label, build in variants[::1 if trial % 2 == 0 else -1]:
            cool(args.cooldown)
            session = clone_session(source, engine)
            result = run(engine, build, session, work, followup, False, args.tokens)
            if result["context"] != args.context:
                raise RuntimeError("Decode did not start at the requested context")
            if result["thermal_before"] != 0 or result["thermal_after"] != 0:
                raise RuntimeError("Thermal pressure changed during measurement: " + repr(result))
            results[label].append(result)
            print(json.dumps(dict(engine=args.engine, variant=label, trial=trial, **result)), flush=True)
            shutil.rmtree(session)
    for label, rows in results.items():
        utilization = statistics.median(row["utilization"] for row in rows)
        print(json.dumps(dict(engine=args.engine, variant=label, phase="median",
                              context=args.context, tokens=args.tokens, trials=args.trials,
                              tokens_s=statistics.median(row["tokens_s"] for row in rows),
                              useful_GB_s=utilization * PEAK / 1e9,
                              utilization=utilization, meets_75_percent=utilization >= 0.75)), flush=True)


if __name__ == "__main__":
    main()
