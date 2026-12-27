"""The Qwen3.5 vision tower on Metal against the NumPy reference.

tests/test_qwen3_5_vision.c runs the engine's own tower (engines/qwen3.5/backend/qwen3_5_vision.c and its
kernels) on patches and writes the image features. They must match ananke/tools/qwen35_export/vision_reference.py,
which matches Hugging Face (tests/test_qwen35_vision.py in ananke). A small random tower is checked on several
grids; when the real Qwen3.8 weights and the saved reference input (tools/qwen35_export/
verify_vision_checkpoint.py --features --patches) are installed, they are checked too. Build the binary
with `make test_qwen3_5_vision`.
"""
import importlib.util
import json
import os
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
MOIRAE = Path(os.environ.get("MOIRAE_PATH") or Path.home() / ".moirae")


def load(name):
    spec = importlib.util.spec_from_file_location("q35v_" + name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


try:
    convert, reference, tiny = load("convert_vision_aot"), load("vision_reference"), load("tiny_checkpoint")
except ImportError as error:
    raise unittest.SkipTest(f"needs torch, safetensors and transformers: {error}")

BINARY = ROOT / "build/qwen3_5_tiny/fp16/test_qwen3_5_vision"


def run_tower(aot, patches, frames, grid_h, grid_w, config=()):
    """Features of FP16 patches through the Metal tower, and the run's standard error."""
    with tempfile.TemporaryDirectory() as directory:
        source, out = Path(directory) / "patches.bin", Path(directory) / "features.bin"
        np.ascontiguousarray(patches, dtype="<f2").tofile(source)
        command = [str(BINARY), str(BINARY.parent / "qwen3_5_kernels.metallib"), str(aot), str(source), str(out),
                   str(frames), str(grid_h), str(grid_w), *map(str, config)]
        run = subprocess.run(command, capture_output=True, text=True, timeout=600)
        if run.returncode:
            raise AssertionError(run.stderr[-800:])
        return np.fromfile(out, dtype=np.float32), run.stderr


@unittest.skipUnless(BINARY.exists(), "run `make test_qwen3_5_vision` to build the test binary")
class VisionTowerTests(unittest.TestCase):
    OVERRIDES = {}  # entries of the tiny tower's configuration to change

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        tiny.make_vision_checkpoint(root, **cls.OVERRIDES)
        cls.dims = convert.VisionDimensions(json.loads((root / "config.json").read_text()))
        cls.aot = root / "vision.aot"
        convert.convert(root, cls.aot, chunk_values=4096)
        cls.weights = reference.load_weights(cls.aot, cls.dims)
        d = cls.dims
        cls.config = (d.heads, d.patch, d.temporal, d.merge, d.grid)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def check(self, frames, grid_h, grid_w, seed):
        patches = np.random.default_rng(seed).normal(size=(frames * grid_h * grid_w, self.dims.patch_values))
        patches = patches.astype(np.float16).astype(np.float32)
        expected = reference.encode(patches, grid_h, grid_w, self.weights, self.dims, frames)
        actual, _ = run_tower(self.aot, patches, frames, grid_h, grid_w, self.config)
        actual = actual.reshape(expected.shape)
        # Activations between the matrix products are FP16, so the two differ by that rounding.
        self.assertLess(np.abs(actual - expected).max(), 0.02 * np.abs(expected).max(),
                        f"largest difference {np.abs(actual - expected).max():.4f} of {np.abs(expected).max():.2f}")
        self.assertGreater(np.corrcoef(actual.ravel(), expected.ravel())[0, 1], 0.9999)

    def test_grids_of_several_shapes(self):
        # 4x6 is a whole number of 32-token tiles for neither axis; 2x2 is one merged token.
        for frames, grid_h, grid_w in ((1, 4, 6), (1, 6, 4), (1, 2, 2), (1, 8, 12), (1, 24, 40)):
            with self.subTest(grid=(frames, grid_h, grid_w)):
                self.check(frames, grid_h, grid_w, 3 + grid_h)

    def test_each_frame_attends_to_itself_only(self):
        self.check(2, 4, 6, 9)
        self.check(3, 2, 4, 10)

    def test_a_grid_that_does_not_fit_is_refused(self):
        patches = np.zeros((3 * 4, self.dims.patch_values), np.float32)
        with self.assertRaises(AssertionError):
            run_tower(self.aot, patches, 1, 3, 4, self.config)  # 3 is not a multiple of the merge size


class WideHeadTowerTests(VisionTowerTests):
    """Heads of 72, the real tower's size, which have an attention kernel of their own (on the matrix units, in
    tiles of 32 queries and 32 keys); every test above runs again, and these cover what a tile boundary can hide."""
    OVERRIDES = dict(num_heads=2, hidden_size=144, intermediate_size=288)

    def test_token_counts_that_are_not_whole_tiles(self):
        # 14 x 22 = 308 patches (9 tiles and a part); 30 x 2 and 2 x 34 are one block's rows or columns.
        for frames, grid_h, grid_w in ((1, 14, 22), (1, 30, 2), (1, 2, 34), (1, 8, 4), (1, 62, 4)):
            with self.subTest(grid=(frames, grid_h, grid_w)):
                self.check(frames, grid_h, grid_w, 21 + grid_h)

    def test_a_frame_ends_inside_a_tile(self):
        # 3 frames of 6 x 10 = 60 patches: the second frame starts at 60 and the third at 120, in the middle of tiles.
        self.check(3, 6, 10, 31)
        self.check(2, 2, 46, 32)

    def test_many_tiles_with_large_scores(self):
        # Larger activations make the running maximum change from tile to tile, which rescales the accumulators.
        patches = np.random.default_rng(5).normal(size=(40 * 24, self.dims.patch_values)) * 8.0
        patches = patches.astype(np.float16).astype(np.float32)
        expected = reference.encode(patches, 24, 40, self.weights, self.dims, 1)
        actual, _ = run_tower(self.aot, patches, 1, 24, 40, self.config)
        actual = actual.reshape(expected.shape)
        self.assertLess(np.abs(actual - expected).max(), 0.03 * np.abs(expected).max())
        self.assertGreater(np.corrcoef(actual.ravel(), expected.ravel())[0, 1], 0.9995)


REAL_AOT = MOIRAE / "bin/qwen3.8-27b/qwen3_5_vision_aot.bin"
REAL_PATCHES = MOIRAE / "bin/qwen3.8-27b/oracles/vision-patches.npy"
REAL_FEATURES = MOIRAE / "bin/qwen3.8-27b/oracles/vision-features.npy"


@unittest.skipUnless(BINARY.exists() and REAL_AOT.exists() and REAL_PATCHES.exists() and REAL_FEATURES.exists(),
                     "the Qwen3.8 vision weights and reference features are not installed")
class RealTowerTests(unittest.TestCase):
    def test_real_weights_match_hugging_face(self):
        patches, expected = np.load(REAL_PATCHES), np.load(REAL_FEATURES)
        actual, log = run_tower(REAL_AOT, patches, 1, 12, 16)
        actual = actual.reshape(expected.shape)
        print("  " + log.strip())
        self.assertLess(np.abs(actual - expected).max(), 0.02 * np.abs(expected).max(),
                        f"largest difference {np.abs(actual - expected).max():.3f} of {np.abs(expected).max():.1f}")
        self.assertGreater(np.corrcoef(actual.ravel(), expected.ravel())[0, 1], 0.9999)


if __name__ == "__main__":
    unittest.main()
