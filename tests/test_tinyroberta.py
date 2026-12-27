#!/usr/bin/env python3
"""Parity checks for Moirae's native TinyRoBERTa QA process."""

import os
from pathlib import Path
import struct
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build/tinyroberta/tinyroberta"
LIBRARY = ROOT / "build/tinyroberta/tinyroberta.metallib"
MODEL = os.environ.get("MOIRAE_TINYROBERTA_MODEL")
WEIGHTS = os.environ.get("MOIRAE_TINYROBERTA_WEIGHTS")
REFERENCE_MODEL = os.environ.get("MOIRAE_TINYROBERTA_REFERENCE_MODEL", MODEL)


@unittest.skipUnless(MODEL and WEIGHTS, "set TinyRoBERTa model and AOT weights")
class TinyRobertaNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        cls.np = np
        cls.tokenizer = AutoTokenizer.from_pretrained(
            MODEL, local_files_only=True, trust_remote_code=False)
        cls.reference = None
        if REFERENCE_MODEL and Path(REFERENCE_MODEL, "model.safetensors").is_file():
            cls.reference = AutoModelForQuestionAnswering.from_pretrained(
                REFERENCE_MODEL, local_files_only=True, trust_remote_code=False)
            cls.reference.eval()
        cls.process = subprocess.Popen(
            [str(BIN), "--weights", WEIGHTS, "--library", str(LIBRARY)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "process"):
            cls.process.stdin.close()
            status = cls.process.wait(timeout=30)
            cls.process.stdout.close()
            cls.process.stderr.close()
            if status:
                raise AssertionError("native TinyRoBERTa exited with %d" % status)

    def test_native_logits_are_valid_and_match_optional_reference(self):
        import torch

        for question, context in (
                ("What was the codename?", "The database migration codename is Juniper Lantern."),
                ("When is the deadline?", "The database migration codename is Juniper Lantern.")):
            encoded = self.tokenizer(
                question, context, truncation="only_second", max_length=384,
                return_offsets_mapping=True, return_tensors="pt")
            encoded.pop("offset_mapping")
            ids = encoded["input_ids"][0].tolist()
            self.process.stdin.write(struct.pack("<%dI" % (len(ids) + 1), len(ids), *ids))
            self.process.stdin.flush()
            native = self.process.stdout.read(len(ids) * 8)
            self.assertEqual(len(native), len(ids) * 8)
            native_values = struct.unpack("<%df" % (len(ids) * 2), native)
            self.assertTrue(self.np.isfinite(native_values).all())
            if self.reference is not None:
                with torch.inference_mode():
                    output = self.reference(**encoded)
                expected = torch.stack((output.start_logits[0], output.end_logits[0]), dim=-1)
                expected = expected.reshape(-1).tolist()
                for actual, reference in zip(native_values, expected):
                    self.assertAlmostEqual(actual, reference, delta=0.05)


if __name__ == "__main__":
    unittest.main()
