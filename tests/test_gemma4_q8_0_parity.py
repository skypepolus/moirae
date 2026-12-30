"""Step 2b parity tests: Q8_0 Metal engine vs. the Step 2a FP16 CPU oracle.

1. Prefill parity: the Metal CLI dump (60 layers, 13 tokens) is
   compared against the CPU oracle dump slice by slice, per-layer
   relative-L2 <= 3%, plus logits agreement and top-1 agreement.
2. Decode parity: greedy decode through the Metal KV cache must
   reproduce the CPU oracle's argmax chain (re-running the CPU prefill
   on the growing prefix each step).

Everything skips cleanly when the Q8_0 AOT, the metallib, or either
CLI is absent. Override paths with GEMMA4_Q8_0_AOT, GEMMA4_METALLIB,
GEMMA4_METAL_CLI, GEMMA4_CPU_CLI.
"""

import importlib.util
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METAL_CLI = Path(os.environ.get("GEMMA4_METAL_CLI",
                                ROOT / "build" / "gemma-4-31b" / "q8_0" / "gemma4_metal_cli"))
CPU_CLI = Path(os.environ.get("GEMMA4_CPU_CLI",
                              ROOT / "build" / "gemma-4-31b" / "gemma4_prefill_cli"))
Q8_0_AOT = Path(os.environ.get("GEMMA4_Q8_0_AOT", "/tmp/gemma4-31B-it-q8_0.aot"))
METALLIB = Path(os.environ.get("GEMMA4_METALLIB",
                               ROOT / "build" / "gemma-4-31b" / "q8_0" / "gemma4_kernels.metallib"))
FP16_AOT = Path(os.environ.get("GEMMA4_FP16_AOT", "/tmp/gemma4-31B-it-fp16.aot"))

PROMPT = [9259, 236764, 1902, 236888, 1174, 563, 496, 1594, 529, 506, 147224, 3958, 236761]

# Q8_0 dequantization vs. FP16 weights: observed max per-layer rel-L2
# ~1.8% over all 61 slices; 3% leaves headroom for other prompts.
HIDDEN_REL_L2_MAX = 3e-2
LOGITS_REL_L2_MAX = 3e-2
DECODE_STEPS = 4


def _load_reader():
    spec = importlib.util.spec_from_file_location(
        "test_gemma4_hf_parity", ROOT / "tests" / "test_gemma4_hf_parity.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.read_dump


read_dump = _load_reader()


def run_cpu_prefill(tokens, dump_path):
    result = subprocess.run(
        [str(CPU_CLI), "--aot", str(FP16_AOT), "--tokens", *[str(t) for t in tokens],
         "--dump", str(dump_path)],
        capture_output=True, text=True, timeout=1800)
    if result.returncode != 0:
        raise AssertionError(f"CPU prefill CLI failed:\n{result.stdout}\n{result.stderr}")


def run_metal(tokens, dump_path=None, decode_steps=0):
    args = [str(METAL_CLI), "--aot", str(Q8_0_AOT), "--metallib", str(METALLIB),
            "--tokens", *[str(t) for t in tokens]]
    if dump_path is not None:
        args += ["--dump", str(dump_path)]
    if decode_steps:
        args += ["--decode-steps", str(decode_steps)]
    result = subprocess.run(args, capture_output=True, text=True, timeout=1800)
    if result.returncode != 0:
        raise AssertionError(f"Metal CLI failed:\n{result.stdout}\n{result.stderr}")
    return result.stdout


class Q8_0PrefillParityTests(unittest.TestCase):
    @unittest.skipUnless(
        METAL_CLI.is_file() and CPU_CLI.is_file() and Q8_0_AOT.is_file()
        and METALLIB.is_file() and FP16_AOT.is_file(),
        "needs the Metal + CPU CLIs, metallib and both AOT files")
    def test_prefill_hidden_states_and_logits(self):
        with tempfile.TemporaryDirectory() as tmp:
            metal_dump, cpu_dump = Path(tmp) / "metal.bin", Path(tmp) / "cpu.bin"
            run_metal(PROMPT, dump_path=metal_dump)
            run_cpu_prefill(PROMPT, cpu_dump)
            n_m, l_m, metal_hidden, metal_logits = read_dump(metal_dump)
            n_c, l_c, cpu_hidden, cpu_logits = read_dump(cpu_dump)
        self.assertEqual((n_m, l_m), (len(PROMPT), 60))
        self.assertEqual((n_c, l_c), (len(PROMPT), 60))

        worst = 0.0
        for layer in range(61):
            rel = float(np.linalg.norm(metal_hidden[layer] - cpu_hidden[layer])
                        / np.linalg.norm(cpu_hidden[layer]))
            worst = max(worst, rel)
            self.assertLessEqual(
                rel, HIDDEN_REL_L2_MAX,
                f"hidden state layer {layer}: rel_L2 {rel:.4%} (worst {worst:.4%})")
        rel_logits = float(np.linalg.norm(metal_logits - cpu_logits)
                           / np.linalg.norm(cpu_logits))
        self.assertLessEqual(rel_logits, LOGITS_REL_L2_MAX,
                             f"logits: rel_L2 {rel_logits:.4%}")
        self.assertEqual(int(np.argmax(metal_logits)), int(np.argmax(cpu_logits)),
                         "top-1 token disagrees with the CPU oracle")


class Q8_0DecodeParityTests(unittest.TestCase):
    @unittest.skipUnless(
        METAL_CLI.is_file() and CPU_CLI.is_file() and Q8_0_AOT.is_file()
        and METALLIB.is_file() and FP16_AOT.is_file(),
        "needs the Metal + CPU CLIs, metallib and both AOT files")
    def test_greedy_decode_matches_cpu_oracle_chain(self):
        stdout = run_metal(PROMPT, decode_steps=DECODE_STEPS)
        metal_tokens = [int(x) for x in re.findall(r"^decode \d+: token (\d+)$", stdout, re.M)]
        self.assertEqual(len(metal_tokens), DECODE_STEPS, f"no decode lines in:\n{stdout}")

        with tempfile.TemporaryDirectory() as tmp:
            dump = Path(tmp) / "cpu_chain.bin"
            prefix = list(PROMPT)
            cpu_tokens = []
            for _ in range(DECODE_STEPS):
                run_cpu_prefill(prefix, dump)
                _, _, _, logits = read_dump(dump)
                nxt = int(logits.argmax())
                cpu_tokens.append(nxt)
                prefix.append(nxt)
        self.assertEqual(metal_tokens, cpu_tokens,
                         f"Metal decode {metal_tokens} != CPU oracle chain {cpu_tokens}")


if __name__ == "__main__":
    unittest.main()