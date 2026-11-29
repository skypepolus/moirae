"""The Qwen3.5 engine's forward pass against the NumPy reference, on a small random model.

tests/test_qwen3_5_forward.c runs the engine's own forward code (the Gated DeltaNet and gated-attention
kernels, the dense engine's GEMMs and norms) on the AOT file the converter writes from a random
Qwen3.5-architecture checkpoint, and writes every position's logits. They must match
ananke/tools/qwen35_export/reference.py, which matches Hugging Face. A prompt is run in one batched pass,
and again as a short batch followed by single-token passes, so that the carried conv and delta-rule state is
checked as well. Build the binaries with `make test_qwen3_5_forward`.
"""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("numpy is required")

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT.parent / "ananke" / "tools" / "qwen35_export"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(ROOT.parent / "ananke" / "tools" / "qwen_export"))


def load(name):
    spec = importlib.util.spec_from_file_location("q35_" + name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


try:
    convert, reference = load("convert_safetensors_aot"), load("reference")
    tiny = load("tiny_checkpoint")
except ImportError as error:
    raise unittest.SkipTest(f"needs torch, safetensors and transformers: {error}")

PROMPT = tiny.PROMPT + [12, 200, 7, 66, 301, 18, 90, 4, 150, 33, 8, 250]  # 20 tokens


class ForwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        tiny.make_checkpoint(root)
        cls.dims = convert.Dimensions(json.loads((root / "config.json").read_text()))
        cls.builds = {}
        for precision in ("fp16", "q8_0"):
            binary = ROOT / f"build/qwen3_5_tiny/{precision}/test_qwen3_5_forward"
            if not binary.exists():
                continue
            path = root / f"{precision}.aot"
            convert.convert(root, path, precision, chunk_values=4096)
            cls.builds[precision] = (binary, path, reference.load_weights(path, cls.dims))
        if not cls.builds:
            raise unittest.SkipTest("run `make test_qwen3_5_forward` to build the test binaries")

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def logits(self, precision, split=None):
        binary, aot, _ = self.builds[precision]
        out = Path(self.directory.name) / "logits.bin"
        library = binary.parent / "qwen3_5_kernels.metallib"
        command = [str(binary), str(library), str(aot), str(out), ",".join(map(str, PROMPT))]
        if split:
            command.append(str(split))
        run = subprocess.run(command, capture_output=True, text=True, timeout=300)
        self.assertEqual(run.returncode, 0, run.stderr[-800:])
        return np.fromfile(out, dtype=np.float32).reshape(len(PROMPT), self.dims.vocab)

    def compare(self, precision, actual):
        expected = reference.forward(PROMPT, self.builds[precision][2], self.dims)
        scale = float(np.abs(expected).max())
        self.assertGreater(scale, 0.05)
        error = float(np.abs(actual - expected).max())
        self.assertLess(error, 0.05 * scale, "max logit error %.4f of %.3f" % (error, scale))
        same = (actual.argmax(-1) == expected.argmax(-1)).mean()
        self.assertGreaterEqual(same, 0.9, "argmax agrees at %.0f%% of positions" % (100 * same))

    def test_one_batched_pass_matches_the_reference(self):
        for precision in self.builds:
            with self.subTest(precision=precision):
                self.compare(precision, self.logits(precision))

    def test_single_token_passes_after_a_batch_carry_the_state(self):
        for precision in self.builds:
            with self.subTest(precision=precision):
                self.compare(precision, self.logits(precision, split=9))

    def test_a_batch_and_single_token_passes_agree(self):
        batched, stepped = self.logits("fp16"), self.logits("fp16", split=1)
        scale = float(np.abs(batched).max())
        self.assertLess(float(np.abs(batched - stepped).max()), 0.05 * scale)


if __name__ == "__main__":
    unittest.main()
