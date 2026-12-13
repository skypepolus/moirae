#!/usr/bin/env python3
"""End-to-end check of every engine against Hugging Face greedy oracles.

For every oracle captured by tools/<engine>_export/capture_hf_oracle.py this
runs the real input frontend, backend and output frontend, then compares the
prompt and generated token IDs in the session history with the oracle.

A mismatch is reported as a near-tie only when the oracle itself scored the
engine's token within NEAR_TIE logits of its own choice at that step; anything
else is a failure.
"""

import argparse
import json
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

MOIRAE = Path(os.environ.get("MOIRAE_PATH") or Path.home() / ".moirae")

# engine -> build directory, binary prefix, backend path, AOT directory holding
# the oracles, and (for engines with several precisions) the weights variable.
ENGINES = {
    "deepseek-v2": dict(build="build/deepseek-v2-lite-chat", prefix="deepseek_v2",
                        backend="build/deepseek-v2-lite-chat/{precision}/deepseek_v2_backend",
                        aot="deepseek-v2-lite-chat"),
    "kanana": dict(build="build/kanana-2-30b-a3b", prefix="kanana",
                   backend="build/kanana-2-30b-a3b/{precision}/kanana_backend", aot="kanana-2-30b-a3b"),
    "qwen": dict(build="build/qwen2.5", prefix="qwen",
                 backend="build/qwen2.5/32b/{precision}/qwen_backend", aot="qwen2.5/32b",
                 weights_env="MOIRAE_QWEN_WEIGHTS"),
    "deepseek-r1": dict(build="build/deepseek-r1-distill-qwen-32b", prefix="deepseek",
                        backend="build/deepseek-r1-distill-qwen-32b/{precision}/deepseek_backend",
                        aot="deepseek-r1-distill-qwen-32b", weights_env="MOIRAE_DEEPSEEK_WEIGHTS"),
    "bitnet": dict(build="build/bitnet-b1.58-2b-4t", prefix="bitnet",
                   backend="build/bitnet-b1.58-2b-4t/fp16/bitnet_backend", aot="bitnet-b1.58-2b-4t"),
    "falcon3": dict(build="build/falcon3-10b-instruct-1.58bit", prefix="falcon3",
                    backend="build/falcon3-10b-instruct-1.58bit/fp16/falcon3_backend",
                    aot="falcon3-10b-instruct-1.58bit"),
    "granite-h": dict(build="build/granite-4.0-h-small", prefix="granite_h",
                      backend="build/granite-4.0-h-small/{precision}/granite_h_backend", aot="granite-4.0-h-small"),
    "codestral": dict(build="build/mamba-codestral-7b", prefix="codestral",
                      backend="build/mamba-codestral-7b/{precision}/codestral_backend", aot="mamba-codestral-7b"),
    "zamba2": dict(build="build/zamba2-7b-instruct", prefix="zamba2",
                   backend="build/zamba2-7b-instruct/{precision}/zamba2_backend", aot="zamba2-7b-instruct"),
    "jamba": dict(build="build/jamba-v0.1", prefix="jamba",
                  backend="build/jamba-v0.1/{precision}/jamba_backend", aot="jamba-v0.1"),
    "granite-8b": dict(build="build/granite-4.2/8b", prefix="granite",
                       backend="build/granite-4.2/8b/{precision}/granite_backend",
                       aot="granite-4.2/8b", weights_env="MOIRAE_GRANITE_WEIGHTS"),
    "granite-30b": dict(build="build/granite-4.2/30b", prefix="granite",
                        backend="build/granite-4.2/30b/{precision}/granite_backend",
                        aot="granite-4.2/30b", weights_env="MOIRAE_GRANITE_WEIGHTS"),
    "granite-30b-512k": dict(build="build/granite-4.2/30b-512k", prefix="granite",
                             backend="build/granite-4.2/30b-512k/{precision}/granite_backend",
                             aot="granite-4.2/30b", weights_env="MOIRAE_GRANITE_WEIGHTS"),
    "r1-llama-70b": dict(build="build/deepseek-r1-distill-llama-70b", prefix="r1_llama",
                         backend="build/deepseek-r1-distill-llama-70b/{precision}/r1_llama_backend",
                         aot="deepseek-r1-distill-llama-70b", weights_env="MOIRAE_GRANITE_WEIGHTS"),
    "qwen-72b": dict(build="build/qwen2.5/72b", prefix="qwen72",
                     backend="build/qwen2.5/72b/{precision}/qwen72_backend",
                     aot="qwen2.5/72b", weights_env="MOIRAE_GRANITE_WEIGHTS"),
    "devstral-123b": dict(build="build/devstral-2-123b-instruct-2512", prefix="devstral",
                          backend="build/devstral-2-123b-instruct-2512/{precision}/devstral_backend",
                          aot="devstral-2-123b-instruct-2512", weights_env="MOIRAE_GRANITE_WEIGHTS"),
    "qwen3.8-27b": dict(build="build/qwen3.8-27b", prefix="qwen3_5", tools_per_precision=True,
                        backend="build/qwen3.8-27b/{precision}/qwen3_5_backend",
                        aot="qwen3.8-27b", weights_env="MOIRAE_QWEN3_5_WEIGHTS",
                        weights_file="qwen3_5_weights_aot.bin"),
    # Qwen3.5-27B has the same architecture and sizes, so the same sources run it (make qwen3_5_v35_all). Its prompts
    # are submitted raw (the frontend's own layout is Qwen3.8's).
    "qwen3.5-27b": dict(build="build/qwen3.5-27b", prefix="qwen3_5", tools_per_precision=True,
                        backend="build/qwen3.5-27b/{precision}/qwen3_5_backend",
                        aot="qwen3.5-27b", weights_env="MOIRAE_QWEN3_5_WEIGHTS",
                        weights_file="qwen3_5_weights_aot.bin"),
}
NEAR_TIE = 0.25
# --all: every engine with the precisions it is built for. The first is the one
# closest to the reference (FP16 where it fits in memory) and decides the exit
# status; the others are reported only, since a quantized model is expected to
# leave an FP16 reference. DeepSeek-R1-Distill-Llama-70B has no full-context
# Q8_0 run, so its Q4_K_M result is the only one.
SUITE = {
    "qwen": ("fp16", "q8_0", "q4_k_m"),
    "deepseek-r1": ("fp16", "q8_0", "q4_k_m"),
    "deepseek-v2": ("fp16", "q8_0", "q4_k_m"),
    "kanana": ("fp16", "q8_0", "q4_k_m"),
    "granite-8b": ("fp16", "q8_0", "q4_k_m"),
    "granite-30b": ("fp16", "q8_0", "q4_k_m"),
    "granite-30b-512k": ("q4_k_m",),
    "granite-h": ("fp16", "q8_0", "q4_k_m"),
    "codestral": ("fp16", "q8_0", "q4_k_m"),
    "zamba2": ("fp16", "q8_0", "q4_k_m"),
    "jamba": ("q8_0", "q4_k_m"),
    "r1-llama-70b": ("q4_k_m",),
    "qwen-72b": ("q8_0", "q4_k_m"),
    "devstral-123b": ("q4_k_m",),
    "qwen3.8-27b": ("fp16", "q4_k_m"),
    "qwen3.5-27b": ("fp16", "q4_k_m"),
    "bitnet": ("fp16",),
    "falcon3": ("fp16",),
}
COMPARE = {"granite-30b-512k": "granite-30b"}


def wait_for(path, seconds):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if path.exists():
            return
        time.sleep(0.2)
    raise RuntimeError(f"timed out waiting for {path}")


IMAGE_RUN = re.compile(r"<\|vision_start\|>(?:<\|image_pad\|>)+<\|vision_end\|>")
# <|vision_start|> then, for each group of frames, its time, <|vision_start|>, the pads and <|vision_end|>.
VIDEO_RUN = re.compile(r"<\|vision_start\|>(?:<[0-9.]+ seconds><\|vision_start\|>(?:<\|video_pad\|>)+<\|vision_end\|>)+"
                       r"<\|vision_end\|>")
CONTROLS = re.compile(r"(<\|im_start\|>|<\|im_end\|>|<think>|</think>|" + VIDEO_RUN.pattern + "|" + IMAGE_RUN.pattern + ")")


def submit_raw_prompt(frontend, session_id, meta):
    """Submits the oracle's rendered prompt as a raw message: control tokens by name, the rest as text. For a
    model whose template the input frontend does not render itself; the prompt's tokens are checked afterwards."""
    parts = []
    for piece in CONTROLS.split(meta["rendered_prompt"]):
        if not piece:
            continue
        if CONTROLS.fullmatch(piece):
            parts.append(b"\x1d" + piece.encode() + b"\x1a")
        else:
            parts.append(b"\x1e" + piece.encode() + b"\x1a")
    run = subprocess.run([frontend, "--session-id", session_id, "--raw"], input=b"\x02" + b"".join(parts) + b"\x03",
                         capture_output=True, timeout=120)
    if run.stdout[:1] != b"\x06":
        raise RuntimeError("the frontend refused the prompt: " + run.stderr.decode(errors="replace"))
    return int(re.search(r"Tokenized (\d+) tokens", run.stderr.decode()).group(1))


def submit_video_prompt(frontend, session, session_id, oracle, meta, video):
    """Like submit_image_prompt, for a video: the file is left as FS clip SUB and the frontend must make the
    oracle's tokens (the time text, the groups of pads) and patches close to the video processor's (the
    processor resizes with torchvision where the frontend uses Pillow's arithmetic, so a level may differ)."""
    incoming = session / "images" / "incoming"
    incoming.mkdir(parents=True, mode=0o700, exist_ok=True)
    (incoming / "clip").write_bytes(video.read_bytes())
    parts = []
    for piece in CONTROLS.split(meta["rendered_prompt"]):
        if not piece:
            continue
        if VIDEO_RUN.fullmatch(piece):
            parts.append(b"\x1c" + b"clip" + b"\x1a")
        elif CONTROLS.fullmatch(piece):
            parts.append(b"\x1d" + piece.encode() + b"\x1a")
        else:
            parts.append(b"\x1e" + piece.encode() + b"\x1a")
    run = subprocess.run([frontend, "--session-id", session_id, "--raw"], input=b"\x02" + b"".join(parts) + b"\x03",
                         capture_output=True, timeout=120)
    if run.stdout[:1] != b"\x06":
        raise RuntimeError("the frontend refused the prompt: " + run.stderr.decode(errors="replace"))
    first = oracle["prompt_ids"].tolist().index(248057)
    written = (session / "images" / f"{first}.patches").read_bytes()
    grid = struct.unpack("<3I", written[8:20])
    patches = np.frombuffer(written[32:], "<f2").reshape(-1, 1536).astype(np.float32)
    expected = oracle["pixel_values_videos"].astype(np.float32)
    if grid != tuple(int(v) for v in oracle["video_grid_thw"]) or patches.shape != expected.shape:
        raise RuntimeError("the frontend's grid is not the video processor's")
    difference = np.abs(patches - expected)
    if difference.max() > 0.05 or (difference > 1e-3).mean() > 0.05:
        raise RuntimeError(f"the frontend's patches are not the video processor's (largest difference "
                           f"{difference.max():.3f})")
    if (incoming / "clip").exists():
        raise RuntimeError("the frontend left the video behind")
    return len(oracle["prompt_ids"])


def submit_image_prompt(frontend, session, session_id, oracle, meta, picture):
    """Submits the oracle's prompt through the real input frontend, picture and all; returns its token count.

    The rendered prompt becomes a raw message: control tokens by name, the picture as FS name SUB (the file
    left where the gateway leaves it), the rest as text. The frontend must make the oracle's tokens and write
    the oracle's patches (the Hugging Face processor's pixel values) for the backend.
    """
    incoming = session / "images" / "incoming"
    incoming.mkdir(parents=True, mode=0o700, exist_ok=True)
    (incoming / "picture.png").write_bytes(picture.read_bytes())
    parts = []
    for piece in CONTROLS.split(meta["rendered_prompt"]):
        if not piece:
            continue
        if IMAGE_RUN.fullmatch(piece):
            parts.append(b"\x1c" + b"picture.png" + b"\x1a")
        elif CONTROLS.fullmatch(piece):
            parts.append(b"\x1d" + piece.encode() + b"\x1a")
        else:
            parts.append(b"\x1e" + piece.encode() + b"\x1a")
    run = subprocess.run([frontend, "--session-id", session_id, "--raw"], input=b"\x02" + b"".join(parts) + b"\x03",
                         capture_output=True, timeout=120)
    if run.stdout[:1] != b"\x06":
        raise RuntimeError("the frontend refused the prompt: " + run.stderr.decode(errors="replace"))
    first = oracle["prompt_ids"].tolist().index(248056)
    written = (session / "images" / f"{first}.patches").read_bytes()
    grid = struct.unpack("<3I", written[8:20])
    patches = np.frombuffer(written[32:], "<f2").reshape(-1, 1536)
    if grid != (1, *(int(v) for v in oracle["image_grid_thw"][1:])) or not np.array_equal(
            patches, oracle["pixel_values"].astype(np.float16)):
        raise RuntimeError("the frontend's patches are not the image processor's")
    if (incoming / "picture.png").exists():
        raise RuntimeError("the frontend left the picture behind")
    return len(oracle["prompt_ids"])


def run_case(oracle_path, timeout, engine, precision, weights, collect=False):
    oracle = np.load(oracle_path)
    meta = json.loads(Path(str(oracle_path) + ".json").read_text())
    if "user_prompt" not in meta:
        raise RuntimeError("oracle lacks user_prompt; recapture it")
    expected_prompt = oracle["prompt_ids"].tolist()
    expected = oracle["generated_ids"].tolist()
    limit = len(expected) if not meta["ended_with_eos"] else min(512, len(expected) + 8)
    build, prefix = Path(engine["build"]), engine["prefix"]
    if engine.get("tools_per_precision"):    # the tools carry the precision's context limit
        build = build / precision
    env = dict(os.environ, MOIRAE_QWEN_MAX_GEN_TOKENS=str(limit))
    if "weights_env" in engine:
        env[engine["weights_env"]] = str(weights or (
            MOIRAE / "bin" / engine["aot"] / precision
            / engine.get("weights_file", "qwen_weights_aot.bin")))
    for name, path in engine.get("env", {}).items():
        env[name] = str(MOIRAE / path)
    session_id = subprocess.run([build / f"{prefix}_session_create"], check=True,
                                capture_output=True, text=True).stdout.strip()
    session = MOIRAE / "session" / session_id
    output = subprocess.Popen([build / f"{prefix}_output_frontend", "--session-id", session_id],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    backend = None
    try:
        wait_for(session / "output.sock", 30)
        backend = subprocess.Popen(
            [engine["backend"].format(precision=precision), "--session-id", session_id,
             "--shutdown-on-complete"], env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        wait_for(session / "backend.sock", 300)
        if "pixel_values_videos" in oracle.files:
            video = oracle_path.parent / meta["video"]
            if not video.is_file():
                print(f"SKIPPED {oracle_path.name}: the video {video} is missing")
                return True
            prompt_count = submit_video_prompt(build / f"{prefix}_input_frontend", session, session_id, oracle, meta,
                                               video)
        elif "pixel_values" in oracle.files:
            picture = oracle_path.parent / meta["image"]
            if not picture.is_file():
                print(f"SKIPPED {oracle_path.name}: the picture {picture} is missing")
                return True
            prompt_count = submit_image_prompt(build / f"{prefix}_input_frontend", session, session_id, oracle, meta,
                                               picture)
        elif meta.get("raw_prompt"):
            prompt_count = submit_raw_prompt(build / f"{prefix}_input_frontend", session_id, meta)
        else:
            frontend = subprocess.run(
                [build / f"{prefix}_input_frontend", "--session-id", session_id,
                 "--prompt", meta["user_prompt"]], check=True, capture_output=True, text=True)
            prompt_count = int(re.search(r"Tokenized (\d+) tokens", frontend.stderr).group(1))
        log, _ = backend.communicate(timeout=timeout)
        if re.search(r"Sampling: temperature", log):
            raise RuntimeError(
                "this backend samples, so its tokens differ on every run; build it greedy "
                "(make SAMPLING=-DMOIRAE_TEMPERATURE=0 ..., which the make test_*_oracle targets do)")
        done = re.search(r"Generation complete: (\d+) tokens( \(EOS\))? in ([\d.]+) s", log)
        if not done:
            raise RuntimeError("backend did not complete:\n" + log)
        count, seconds = int(done.group(1)), float(done.group(3))
        # The 32B backends do not log EOS; stopping short of the cap implies it.
        eos = bool(done.group(2)) or ("weights_env" in engine and count < limit)
        tokens = np.fromfile(session / "history.tokens", dtype=np.uint32,
                             count=prompt_count + count).tolist()
    finally:
        if backend and backend.poll() is None:
            backend.terminate()
        output.terminate()
        output.wait()

    if collect:
        return {
            "prompt": tokens[:prompt_count],
            "actual": tokens[prompt_count:],
            "eos": eos,
            "seconds": seconds,
            "ended_with_eos": meta["ended_with_eos"],
        }

    name = oracle_path.name
    if tokens[:prompt_count] != expected_prompt:
        print(f"FAIL {name}: prompt tokenization differs "
              f"({prompt_count} vs {len(expected_prompt)} tokens)")
        return False
    actual = tokens[prompt_count:]
    for step, (a, e) in enumerate(zip(actual, expected)):
        if a != e:
            top, ids = oracle["top_logits"][step], oracle["top_ids"][step].tolist()
            # Margin between the oracle's choice and the token the engine chose.
            margin = float(top[0] - top[ids.index(a)]) if a in ids else None
            if margin is not None and margin < NEAR_TIE:
                print(f"NEAR-TIE {name}: {step} tokens match, then oracle margin "
                      f"{margin:.3f} between {e} and {a}")
                return True
            detail = f"oracle margin {margin:.3f}" if margin is not None else "not in oracle top 5"
            print(f"FAIL {name}: step {step} got {a}, expected {e} ({detail})")
            return False
    if len(actual) != len(expected) or eos != meta["ended_with_eos"]:
        print(f"FAIL {name}: generated {len(actual)} tokens (EOS={eos}), "
              f"expected {len(expected)} (EOS={meta['ended_with_eos']})")
        return False
    print(f"PASS {name}: {prompt_count} prompt + {len(actual)} generated tokens match"
          f"{' through EOS' if eos else ''} ({seconds:.2f} s)")
    return True


def compare_case(oracle_path, timeout, engine, reference, precision, weights):
    actual = run_case(oracle_path, timeout, engine, precision, weights, True)
    baseline = run_case(oracle_path, timeout, reference, precision, weights, True)
    if (actual["prompt"] == baseline["prompt"] and actual["actual"] == baseline["actual"]
            and actual["eos"] == baseline["eos"]):
        print(f"PASS {oracle_path.name}: extended profile matches the standard profile "
              f"for {len(actual['prompt'])} prompt + {len(actual['actual'])} generated tokens")
        return True
    print(f"FAIL {oracle_path.name}: extended profile differs from the standard profile "
          f"({len(actual['actual'])} vs {len(baseline['actual'])} generated tokens, "
          f"EOS={actual['eos']} vs {baseline['eos']})")
    return False


def run_suite(timeout):
    """One line per engine and precision; fails only if a deciding precision does."""
    home = MOIRAE / "bin"
    failed = False
    started = time.time()
    for name, precisions in SUITE.items():
        engine = ENGINES[name]
        for index, precision in enumerate(precisions):
            label = f"{name:13s} {precision:7s}"
            decides = index == 0
            if not Path(engine["backend"].format(precision=precision)).exists():
                state = "backend not built"
            elif not list((home / engine["aot"] / "oracles").glob("*.npz")):
                state = "no oracles"
            elif not list((home / engine["aot"] / precision).glob("*weights_aot.bin")):
                state = "no weights"
            else:
                state = None
            if state:
                # Missing pieces are not a regression, but they are not a pass either.
                print(f"{label} SKIPPED ({state})", flush=True)
                continue
            try:
                command = [sys.executable, __file__, "--engine", name, "--precision", precision,
                           "--timeout", str(timeout)]
                if name in COMPARE:
                    command += ["--compare-engine", COMPARE[name]]
                run = subprocess.run(command, capture_output=True, text=True, timeout=timeout * 6)
                lines = (run.stdout + run.stderr).splitlines()
            except subprocess.TimeoutExpired:
                run, lines = None, ["timed out"]
            counts = {kind: sum(line.startswith(kind) for line in lines) for kind in ("PASS", "NEAR-TIE", "FAIL")}
            summary = f"{counts['PASS']} match, {counts['NEAR-TIE']} near-tie, {counts['FAIL']} diverge"
            if run is None or (run.returncode and not counts["FAIL"]):
                # The run itself broke: always a failure, whatever the precision.
                print(f"{label} ERROR: {lines[-1] if lines else 'no output'}", flush=True)
                failed = True
            elif counts["FAIL"] and decides:
                print(f"{label} FAILED  {summary}", flush=True)
                for line in lines:
                    if line.startswith("FAIL"):
                        print("    " + line)
                failed = True
            else:
                print(f"{label} {'ok    ' if decides else 'info  '}  {summary}", flush=True)
    print(f"{'Some deciding runs failed' if failed else 'All deciding runs passed'} "
          f"({time.time() - started:.0f} s). Lines marked info are quantized runs, reported only.")
    return not failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true",
                        help="run every engine and precision and print one line for each")
    parser.add_argument("--engine", choices=sorted(ENGINES), default="deepseek-v2")
    parser.add_argument("--precision", choices=("fp16", "q8_0", "q4_k_m"), default="fp16",
                        help="backend precision (the ternary engines have only fp16); oracles are FP16, so "
                             "quantized backends are expected to diverge")
    parser.add_argument("--weights", type=Path,
                        help="AOT weight file for the engines with a weights_env (default: the installed one)")
    parser.add_argument("--compare-engine", choices=sorted(ENGINES),
                        help="compare generated tokens with another build instead of the FP16 oracle")
    parser.add_argument("--oracle-dir", type=Path,
                        help="default: $MOIRAE_PATH/bin/<model>/oracles (~/.moirae/bin/<model>/oracles)")
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()
    if args.all:
        sys.exit(0 if run_suite(args.timeout) else 1)
    engine = ENGINES[args.engine]
    oracle_dir = args.oracle_dir or MOIRAE / "bin" / engine["aot"] / "oracles"
    oracles = sorted(oracle_dir.glob("*.npz"))
    if not oracles:
        sys.exit(f"no oracles in {oracle_dir}; run capture_hf_oracle.py first")
    results = [
        compare_case(path, args.timeout, engine, ENGINES[args.compare_engine],
                     args.precision, args.weights)
        if args.compare_engine else
        run_case(path, args.timeout, engine, args.precision, args.weights)
        for path in oracles
    ]
    if not all(results):
        sys.exit(1)
    print(f"All {len(results)} oracle cases passed")


if __name__ == "__main__":
    main()
