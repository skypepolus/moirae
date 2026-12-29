"""Step 2c parity tests: Q4_K_M Metal engine vs. the Q8_0 Metal engine.

Q4_K_M quantization noise is amplified by Gemma 4's large late-layer
hidden-state outliers: per-layer relative-L2 against Q8_0 grows
smoothly from ~1% in early layers to ~20% in the deepest ones, while
both higher-precision references agree with each other at <=2%. So the
gates here separate structural correctness from quantization noise:

* prefill: every hidden-state slice is finite (no NaN/garbage from a
  misread Q4_K/Q6_K block); layers 0..10 agree to <=3% relative-L2
  (the dequant path is structurally correct); all 61 slices stay
  within 25% (a single misread tensor type blows past this); logits
  agree to <=10% and top-1 matches.
* decode: greedy decode through the Q4_K_M KV cache reproduces the
  Q8_0 engine's token chain.

Everything skips cleanly when the Q4_K_M AOT, either metallib, or
either CLI is absent. Override paths with GEMMA4_Q4_K_M_AOT,
GEMMA4_Q4_K_M_METALLIB, GEMMA4_Q4_K_M_CLI, GEMMA4_Q8_0_AOT,
GEMMA4_METALLIB, GEMMA4_METAL_CLI.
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
Q4_CLI = Path(os.environ.get("GEMMA4_Q4_K_M_CLI",
                             ROOT / "build" / "gemma-4-31b" / "q4_k_m" / "gemma4_metal_cli"))
Q8_CLI = Path(os.environ.get("GEMMA4_METAL_CLI",
                             ROOT / "build" / "gemma-4-31b" / "q8_0" / "gemma4_metal_cli"))
Q4_AOT = Path(os.environ.get("GEMMA4_Q4_K_M_AOT", "/tmp/gemma4-31B-it-q4_k_m.aot"))
Q4_METALLIB = Path(os.environ.get(
    "GEMMA4_Q4_K_M_METALLIB", ROOT / "build" / "gemma-4-31b" / "q4_k_m" / "gemma4_kernels.metallib"))
Q8_AOT = Path(os.environ.get("GEMMA4_Q8_0_AOT", "/tmp/gemma4-31B-it-q8_0.aot"))
Q8_METALLIB = Path(os.environ.get(
    "GEMMA4_METALLIB", ROOT / "build" / "gemma-4-31b" / "q8_0" / "gemma4_kernels.metallib"))

PROMPT = [9259, 236764, 1902, 236888, 1174, 563, 496, 1594, 529, 506, 147224, 3958, 236761]

EARLY_REL_L2_MAX = 3e-2   # layers 0..10: structural dequant correctness
ALL_REL_L2_MAX = 25e-2    # all 61 slices: catches misread tensor types
LOGITS_REL_L2_MAX = 10e-2
DECODE_STEPS = 6


def _load_reader():
    spec = importlib.util.spec_from_file_location(
        "test_gemma4_hf_parity", ROOT / "tests" / "test_gemma4_hf_parity.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.read_dump


read_dump = _load_reader()


def run_metal(cli, aot, metallib, precision, tokens, dump_path=None, decode_steps=0):
    args = [str(cli), "--aot", str(aot), "--metallib", str(metallib),
            "--tokens", *[str(t) for t in tokens], "--precision", precision]
    if dump_path is not None:
        args += ["--dump", str(dump_path)]
    if decode_steps:
        args += ["--decode-steps", str(decode_steps)]
    result = subprocess.run(args, capture_output=True, text=True, timeout=1800)
    if result.returncode != 0:
        raise AssertionError(f"{precision} CLI failed:\n{result.stdout}\n{result.stderr}")
    return result.stdout


class Q4_K_MPrefillParityTests(unittest.TestCase):
    @unittest.skipUnless(
        Q4_CLI.is_file() and Q8_CLI.is_file() and Q4_AOT.is_file()
        and Q4_METALLIB.is_file() and Q8_AOT.is_file() and Q8_METALLIB.is_file(),
        "needs both Metal CLIs, both metallibs and both AOT files")
    def test_prefill_finite_and_close(self):
        with tempfile.TemporaryDirectory() as tmp:
            q4_dump, q8_dump = Path(tmp) / "q4.bin", Path(tmp) / "q8.bin"
            run_metal(Q4_CLI, Q4_AOT, Q4_METALLIB, "q4_k_m", PROMPT, dump_path=q4_dump)
            run_metal(Q8_CLI, Q8_AOT, Q8_METALLIB, "q8_0", PROMPT, dump_path=q8_dump)
            _, _, q4_hidden, q4_logits = read_dump(q4_dump)
            _, _, q8_hidden, q8_logits = read_dump(q8_dump)

        for layer in range(61):
            self.assertTrue(np.isfinite(q4_hidden[layer]).all(),
                            f"Q4_K_M hidden state layer {layer} is not finite")
            rel = float(np.linalg.norm(q4_hidden[layer] - q8_hidden[layer])
                        / np.linalg.norm(q8_hidden[layer]))
            bound = EARLY_REL_L2_MAX if layer <= 10 else ALL_REL_L2_MAX
            self.assertLessEqual(rel, bound,
                                 f"hidden state layer {layer}: rel_L2 {rel:.4%} "
                                 f"(bound {bound:.0%})")
        rel_logits = float(np.linalg.norm(q4_logits - q8_logits) / np.linalg.norm(q8_logits))
        self.assertLessEqual(rel_logits, LOGITS_REL_L2_MAX,
                             f"logits: rel_L2 {rel_logits:.4%}")
        self.assertEqual(int(np.argmax(q4_logits)), int(np.argmax(q8_logits)),
                         "top-1 token disagrees with the Q8_0 engine")


class Q4_K_MDecodeParityTests(unittest.TestCase):
    @unittest.skipUnless(
        Q4_CLI.is_file() and Q8_CLI.is_file() and Q4_AOT.is_file()
        and Q4_METALLIB.is_file() and Q8_AOT.is_file() and Q8_METALLIB.is_file(),
        "needs both Metal CLIs, both metallibs and both AOT files")
    def test_greedy_decode_matches_q8_0(self):
        def decode_tokens(cli, aot, metallib, precision):
            stdout = run_metal(cli, aot, metallib, precision, PROMPT,
                               decode_steps=DECODE_STEPS)
            return [int(x) for x in re.findall(r"^decode \d+: token (\d+)$", stdout, re.M)]

        q4_tokens = decode_tokens(Q4_CLI, Q4_AOT, Q4_METALLIB, "q4_k_m")
        q8_tokens = decode_tokens(Q8_CLI, Q8_AOT, Q8_METALLIB, "q8_0")
        self.assertEqual(len(q4_tokens), DECODE_STEPS)
        self.assertEqual(len(q8_tokens), DECODE_STEPS)
        self.assertEqual(q4_tokens, q8_tokens,
                         f"Q4_K_M decode {q4_tokens} != Q8_0 decode {q8_tokens}")


if __name__ == "__main__":
    unittest.main()