"""Step 2a parity tests for the Gemma 4 31B FP16 CPU oracle.

Two layers of checks, both skipped cleanly when their inputs are absent:

1. Real-artifact smoke test: the prefill CLI maps the real FP16 AOT and
   runs 6 layers (covering one full layer) on a short prompt; the dump
   shape is checked and every value must be finite.
2. HF parity: when a reference dump captured by
   ananke/tools/gemma4_export/capture_hf_oracle.py exists, the oracle's
   per-layer hidden states and final logits are compared against it.

Override paths with GEMMA4_PREFILL_CLI, GEMMA4_FP16_AOT, GEMMA4_HF_ORACLE.
"""

import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLI = Path(os.environ.get("GEMMA4_PREFILL_CLI",
                          ROOT / "build" / "gemma-4-31b" / "gemma4_prefill_cli"))
AOT = Path(os.environ.get("GEMMA4_FP16_AOT", "/tmp/gemma4-31B-it-fp16.aot"))
ORACLE = Path(os.environ.get(
    "GEMMA4_HF_ORACLE", ROOT / "tests" / "fixtures" / "gemma4_hf_oracle.npz"))

HIDDEN = 5376
VOCAB = 262144

# BF16 reference vs FP16 weights with fp32 accumulation: relative
# agreement at the 1e-2 level is expected; the assertions report the
# worst layer so tolerances can be recalibrated from real runs.
HIDDEN_RTOL = 2e-2
HIDDEN_ATOL = 2e-2
LOGITS_RTOL = 5e-2
LOGITS_ATOL = 5e-2


def run_prefill(tokens, layers, dump_path):
    result = subprocess.run(
        [str(CLI), "--aot", str(AOT), "--tokens", *[str(t) for t in tokens],
         "--layers", str(layers), "--dump", str(dump_path)],
        capture_output=True, text=True, timeout=1800)
    if result.returncode != 0:
        raise AssertionError(
            f"prefill CLI failed ({result.returncode}):\n"
            f"{result.stdout}\n{result.stderr}")
    return result.stdout


def read_dump(path):
    with open(path, "rb") as handle:
        header = handle.readline().decode("ascii").strip()
        fields = dict(part.split("=", 1) for part in header.split()[2:])
        n_tokens = int(fields["n_tokens"])
        num_layers = int(fields["num_layers"])
        hidden_count = (num_layers + 1) * n_tokens * HIDDEN
        hidden = np.fromfile(handle, dtype="<f4", count=hidden_count)
        logits = np.fromfile(handle, dtype="<f4", count=VOCAB)
    if hidden.size != hidden_count or logits.size != VOCAB:
        raise AssertionError(f"truncated dump {path}: hidden {hidden.size}, logits {logits.size}")
    return n_tokens, num_layers, hidden.reshape(num_layers + 1, n_tokens, HIDDEN), logits


class PrefillSmokeTests(unittest.TestCase):
    @unittest.skipUnless(CLI.is_file() and AOT.is_file(),
                         "needs the prefill CLI and the FP16 AOT")
    def test_real_aot_six_layers_finite(self):
        with tempfile.TemporaryDirectory() as tmp:
            dump = Path(tmp) / "dump.bin"
            run_prefill([2, 220, 1234], layers=6, dump_path=dump)
            n_tokens, num_layers, hidden, logits = read_dump(dump)
        self.assertEqual((n_tokens, num_layers), (3, 6))
        self.assertTrue(np.isfinite(hidden).all(), "non-finite hidden state")
        self.assertTrue(np.isfinite(logits).all(), "non-finite logits")


class HFParityTests(unittest.TestCase):
    @unittest.skipUnless(CLI.is_file() and AOT.is_file() and ORACLE.is_file(),
                         "needs the prefill CLI, FP16 AOT and HF oracle dump")
    def test_hidden_states_and_logits_match_hf(self):
        reference = np.load(ORACLE)
        token_ids = [int(t) for t in reference["token_ids"]]
        ref_hidden = reference["hidden_states"].astype(np.float32)
        ref_logits = reference["logits"].astype(np.float32)
        self.assertEqual(ref_hidden.shape[1:], (len(token_ids), HIDDEN))

        with tempfile.TemporaryDirectory() as tmp:
            dump = Path(tmp) / "dump.bin"
            run_prefill(token_ids, layers=60, dump_path=dump)
            n_tokens, num_layers, hidden, logits = read_dump(dump)
        self.assertEqual((n_tokens, num_layers), (len(token_ids), 60))

        worst = 0.0
        for layer in range(ref_hidden.shape[0]):
            diff = np.abs(hidden[layer] - ref_hidden[layer])
            worst = max(worst, float(diff.max()))
            self.assertTrue(
                np.allclose(hidden[layer], ref_hidden[layer],
                            rtol=HIDDEN_RTOL, atol=HIDDEN_ATOL),
                f"hidden state layer {layer}: max abs diff {diff.max():.6g} "
                f"(worst layer so far {worst:.6g})")

        self.assertTrue(
            np.allclose(logits, ref_logits[-1], rtol=LOGITS_RTOL, atol=LOGITS_ATOL),
            f"logits: max abs diff {np.abs(logits - ref_logits[-1]).max():.6g}")
        self.assertEqual(int(np.argmax(logits)), int(np.argmax(ref_logits[-1])),
                         "top-1 token disagrees with HF")


if __name__ == "__main__":
    unittest.main()