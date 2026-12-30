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

# BF16 reference vs FP16 weights with fp32 accumulation: per-layer
# relative-L2 agreement of ~1-2% is expected (BF16 rounding in the
# reference, amplified by residual cancellation). Elementwise allclose
# is not a sound criterion here: a handful of near-zero elements miss
# by >2% while the vectors agree to ~0.5% in L2. The assertions report
# the worst layer so thresholds can be recalibrated from real runs.
HIDDEN_REL_L2_MAX = 3e-2
LOGITS_REL_L2_MAX = 3e-2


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


def read_output_norm(aot_path):
    """Read output_norm.weight (FP32) from an AOTW v1 file."""
    import struct
    with open(aot_path, "rb") as handle:
        magic, _version, count, _pad, _total, _res = struct.unpack(
            "<4sIIIQQ", handle.read(32))
        if magic != b"AOTW":
            raise AssertionError(f"{aot_path} is not an AOTW file")
        for _ in range(count):
            name = handle.read(40).rstrip(b"\0").decode("ascii")
            _typ, _rank, offset, size = struct.unpack("<IIQQ", handle.read(24))
            if name == "output_norm.weight":
                handle.seek(offset)
                return np.frombuffer(handle.read(size), dtype="<f4").copy()
    raise AssertionError("output_norm.weight not found in AOT")


def rmsnorm(x, weight, eps=1e-6):
    """Gemma4RMSNorm in fp32: x * rsqrt(mean(x^2) + eps) * weight."""
    return (x * np.float32(1.0 / np.sqrt(
        (x.astype(np.float64) ** 2).mean(-1, keepdims=True) + eps))) * weight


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

        # Slices 0..59 are directly comparable: embedding, then one
        # slice per decoder layer, all pre-final-norm. HF's slice 60 is
        # the post-final-norm state, so apply output_norm to ours first.
        worst = 0.0
        for layer in range(60):
            rel = float(np.linalg.norm(hidden[layer] - ref_hidden[layer])
                        / np.linalg.norm(ref_hidden[layer]))
            worst = max(worst, rel)
            self.assertLessEqual(
                rel, HIDDEN_REL_L2_MAX,
                f"hidden state layer {layer}: rel_L2 {rel:.4%} "
                f"(worst layer so far {worst:.4%})")

        final_normed = rmsnorm(hidden[60], read_output_norm(AOT))
        rel_final = float(np.linalg.norm(final_normed - ref_hidden[60])
                          / np.linalg.norm(ref_hidden[60]))
        self.assertLessEqual(rel_final, HIDDEN_REL_L2_MAX,
                             f"post-final-norm state: rel_L2 {rel_final:.4%}")

        rel_logits = float(np.linalg.norm(logits - ref_logits[-1])
                           / np.linalg.norm(ref_logits[-1]))
        self.assertLessEqual(rel_logits, LOGITS_REL_L2_MAX,
                             f"logits: rel_L2 {rel_logits:.4%}")
        self.assertEqual(int(np.argmax(logits)), int(np.argmax(ref_logits[-1])),
                         "top-1 token disagrees with HF")


if __name__ == "__main__":
    unittest.main()