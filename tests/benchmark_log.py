#!/usr/bin/env python3
"""Run the long-context benchmark prompt and append a row to BENCHMARK.md.

Each row is keyed by the short git commit of HEAD.  The working tree must be
clean unless --allow-dirty is given, so the commit identifies the code that was
measured.  Use --dry-run to print the row without writing it.
"""

import argparse
import datetime
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decode_regression as dr  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LABELS = {"qwen": "Qwen 2.5 32B", "deepseek-r1": "DeepSeek-R1-Distill-Qwen-32B"}
PRECISIONS = {"fp16": "FP16", "q8_0": "Q8_0", "q4_k_m": "Q4_K_M"}


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True,
                          capture_output=True, text=True).stdout.strip()


def hardware():
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                              capture_output=True, text=True).stdout.strip()
    except OSError:
        chip = ""
    return chip or platform.processor() or platform.machine()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=sorted(dr.ENGINES), required=True)
    parser.add_argument("--precision", choices=sorted(PRECISIONS), required=True)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--hardware", default=None, help="override detected hardware")
    parser.add_argument("--notes", default="single trial")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--file", type=Path, default=ROOT / "BENCHMARK.md")
    args = parser.parse_args()

    log_path = args.file.resolve().relative_to(ROOT).as_posix()
    dirty = bool(git("status", "--porcelain", "--untracked-files=no",
                     "--", ".", f":(exclude){log_path}"))
    if dirty and not args.allow_dirty:
        sys.exit("working tree is dirty; commit first or pass --allow-dirty")

    commit = git("rev-parse", "--short", "HEAD") + ("-dirty" if dirty else "")
    _, stats = dr.run(args.engine, args.precision, dr.PROMPTS[-1], args.max_tokens)
    prefill = stats["prefill_tok_s"]
    row = (f"| {commit} | {datetime.date.today()} | {args.hardware or hardware()} "
           f"| {LABELS[args.engine]} {PRECISIONS[args.precision]} "
           f"| {stats['prompt_tokens']} | {args.max_tokens} "
           f"| {'' if prefill is None else f'{prefill:.2f}'} "
           f"| {stats['decode_tok_s']:.2f} | {args.notes} |")
    print(row)
    if args.dry_run:
        return
    text = args.file.read_text()
    args.file.write_text(text.rstrip("\n") + "\n" + row + "\n")
    print(f"Appended to {args.file}")


if __name__ == "__main__":
    main()
