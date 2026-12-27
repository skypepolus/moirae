import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
MODEL = os.environ.get("MOIRAE_MINILM_MODEL")
WEIGHTS = os.environ.get("MOIRAE_MINILM_WEIGHTS")
REFERENCE_MODEL = os.environ.get("MOIRAE_MINILM_REFERENCE_MODEL", MODEL)
BINARY = ROOT / "build" / "minilm" / "minilm"
LIBRARY = ROOT / "build" / "minilm" / "minilm.metallib"


@unittest.skipUnless(MODEL and WEIGHTS, "set MOIRAE_MINILM_MODEL and MOIRAE_MINILM_WEIGHTS")
class MiniLMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        from transformers import AutoTokenizer
        cls.np = np
        cls.tokenizer = AutoTokenizer.from_pretrained(
            MODEL, local_files_only=True, trust_remote_code=False, use_fast=True)
        cls.reference = None
        if REFERENCE_MODEL and Path(REFERENCE_MODEL, "model.safetensors").is_file():
            from sentence_transformers import SentenceTransformer
            cls.reference = SentenceTransformer(
                REFERENCE_MODEL, local_files_only=True,
                trust_remote_code=False, device="cpu")
        cls.command = [str(BINARY), "--weights", WEIGHTS, "--library", str(LIBRARY)]

    def test_native_matches_reference_for_multiple_inputs(self):
        texts = ["The feline sleeps on a couch.", "A cat rests on a sofa.",
                 "Résumé: café, 東京, and punctuation!", "word " * 120,
                 "the " * 254]
        frames = bytearray()
        for text in texts:
            ids = self.tokenizer(text, add_special_tokens=True)["input_ids"]
            self.assertLessEqual(len(ids), 256)
            frames.extend(struct.pack("<%dI" % (len(ids) + 1), len(ids), *ids))
        result = subprocess.run(self.command, input=bytes(frames), capture_output=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        self.assertEqual(len(result.stdout), len(texts) * 384 * 4)
        actual = self.np.frombuffer(result.stdout, dtype="<f4").reshape(len(texts), 384)
        self.assertTrue(self.np.isfinite(actual).all())
        self.assertLess(float(self.np.max(self.np.abs(self.np.linalg.norm(actual, axis=1)
                                                    - 1.0))), 1e-5)
        if self.reference is not None:
            expected = self.reference.encode(
                texts, normalize_embeddings=True, show_progress_bar=False)
            self.assertLess(float(self.np.max(self.np.abs(actual - expected))), 1e-4)
            self.assertGreater(
                float(self.np.min(self.np.sum(actual * expected, axis=1))), 0.99999)

    def test_native_batch_matches_individual_frames(self):
        texts = ["The feline sleeps on a couch.", "A cat rests on a sofa.",
                 "A much longer sentence " * 20, "A short sentence."]
        sequences = [self.tokenizer(text, add_special_tokens=True)["input_ids"]
                     for text in texts]
        batch = bytearray(struct.pack("<II", 0, len(sequences)))
        for ids in sequences:
            batch.extend(struct.pack("<%dI" % (len(ids) + 1), len(ids), *ids))
        batched = subprocess.run(
            self.command, input=bytes(batch), capture_output=True, timeout=120)
        self.assertEqual(batched.returncode, 0, batched.stderr.decode())
        actual = self.np.frombuffer(batched.stdout, dtype="<f4").reshape(len(texts), 384)
        if self.reference is not None:
            expected = self.reference.encode(
                texts, normalize_embeddings=True, show_progress_bar=False)
            self.assertLess(float(self.np.max(self.np.abs(actual - expected))), 1e-4)
            self.assertGreater(
                float(self.np.min(self.np.sum(actual * expected, axis=1))), 0.99999)

        individual = []
        for ids in sequences:
            frame = struct.pack("<%dI" % (len(ids) + 1), len(ids), *ids)
            result = subprocess.run(
                self.command, input=frame, capture_output=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            individual.append(self.np.frombuffer(result.stdout, dtype="<f4"))
        self.assertLess(float(self.np.max(self.np.abs(actual - self.np.stack(individual)))),
                        1e-5)

    def test_invalid_frames_and_weights_fail(self):
        for frame in (struct.pack("<II", 0, 0), struct.pack("<II", 0, 17),
                      struct.pack("<I", 257),
                      struct.pack("<II", 1, 30522), struct.pack("<I", 2) + b"\x01"):
            result = subprocess.run(self.command, input=frame, capture_output=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, b"")
            with tempfile.TemporaryDirectory() as directory:
                corrupt = Path(directory) / "corrupt.aot"
                shutil.copyfile(WEIGHTS, corrupt)
                with corrupt.open("r+b") as output:
                    output.seek(64)
                    byte = output.read(1)
                    output.seek(64)
                    output.write(bytes([byte[0] ^ 1]))
                result = subprocess.run([str(BINARY), "--weights", str(corrupt),
                                         "--library", str(LIBRARY)], capture_output=True, timeout=30)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b"invalid or unreadable weights", result.stderr)
            self.assertIn(b"minilm:", result.stderr)
        result = subprocess.run([str(BINARY), "--weights", "/nonexistent",
                                 "--library", str(LIBRARY)], capture_output=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, b"")


if __name__ == "__main__":
    unittest.main()
