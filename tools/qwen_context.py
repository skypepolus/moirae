#!/usr/bin/env python3
"""The context limit to build a Qwen3.5/3.8 engine with, from the Mac's memory.

    python3 tools/qwen_context.py [--precision fp16|q8_0|q4_k_m] [--memory BYTES] [--weights BYTES]

prints the largest of 16K, 32K, 64K, 128K and 256K tokens for which the weights of the precision, the KV cache of that many
tokens and the engine's other buffers fit in 75% of the physical memory (16K when none does). The limit is compiled into
the engine of the precision and into its session tools and frontends, so each precision has its own: FP16 gets less than
Q4_K_M on the same Mac. The KV cache is a sparse file whose pages cost nothing until written, so a limit that a
conversation does not reach costs nothing.

The Makefile uses a shell-native copy of this calculation for
QWEN35_27B_CONTEXT_<precision> so a clean build needs no Python. This script is
the reference and test oracle; any precision can still be set by hand.
"""
import argparse
import subprocess
import sys

KV_BYTES_PER_TOKEN = 64 * 1024             # 16 of the 64 layers use attention: K and V, 4 KV heads of 256, fp16
OTHER_BYTES = 768 * 1024 ** 2              # the rest of the engine's reserve (4,862.6 MiB at 64K, less 4 GiB of KV cache)
MEMORY_SHARE = 0.75                        # what the model may take of the physical memory
CANDIDATES = (262144, 131072, 65536, 32768, 16384)
# qwen3_5_weights_aot.bin of Qwen3.8-27B and Qwen3.5-27B (ananke/tools/aot_install.py); no Q8_0 file exists, so its size is
# the parameters (26.9 billion) at 34 bytes a block of 32.
WEIGHTS = {"fp16": 53801746432, "q8_0": 28584000000, "q4_k_m": 16250716160}
Q4_K_M_WEIGHTS = WEIGHTS["q4_k_m"]


def context_for(memory_bytes, weights_bytes):
    """The largest candidate that fits `memory_bytes`, or the smallest when none does."""
    room = MEMORY_SHARE * memory_bytes - weights_bytes - OTHER_BYTES
    for tokens in CANDIDATES:
        if tokens * KV_BYTES_PER_TOKEN <= room:
            return tokens
    return CANDIDATES[-1]


def physical_memory():
    return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True).stdout)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--memory", type=int, help="physical memory in bytes (default: this Mac's)")
    parser.add_argument("--precision", choices=sorted(WEIGHTS), default="q4_k_m")
    parser.add_argument("--weights", type=int, help="size of the weights file in bytes (default: the precision's)")
    args = parser.parse_args(argv)
    try:
        memory = args.memory or physical_memory()
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        print("qwen_context: cannot read the physical memory (%s); using 65536" % exc, file=sys.stderr)
        print(65536)
        return 0
    print(context_for(memory, args.weights or WEIGHTS[args.precision]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
