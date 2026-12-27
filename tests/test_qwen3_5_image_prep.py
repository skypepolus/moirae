"""The Qwen3.8 input frontend's image preprocessing (engines/qwen3.5/frontend/qwen3_5_image_prep.c) against
Pillow and the Hugging Face image processor: the same resize bytes, the same grid, the same patches."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    from PIL import Image
except ImportError:
    raise unittest.SkipTest("Pillow is required")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "ananke" / "tools" / "qwen35_export"))
sys.path.insert(0, str(ROOT.parent / "ananke" / "tools" / "qwen_export"))
BINARY = ROOT / "build/test_qwen3_5_image_prep"
MIN_PIXELS, MAX_PIXELS = 65536, 16777216


def run(*arguments):
    result = subprocess.run([str(BINARY), *map(str, arguments)], capture_output=True, text=True, timeout=120)
    return result


@unittest.skipUnless(BINARY.exists(), "run `make test_qwen3_5_image_prep` to build the test binary")
class ImagePrepTests(unittest.TestCase):
    def picture(self, height, width, seed):
        rng = np.random.default_rng(seed)
        # Smooth parts and noise, so that the filter's rounding and clipping both get exercised.
        base = rng.integers(0, 256, (max(height // 8, 2), max(width // 8, 2), 3), dtype=np.uint8)
        smooth = np.asarray(Image.fromarray(base).resize((width, height), Image.BILINEAR))
        noise = rng.integers(-40, 41, smooth.shape)
        return np.clip(smooth.astype(int) + noise, 0, 255).astype(np.uint8)

    def test_resizing_is_pillows_bicubic_byte_for_byte(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        source, out = Path(directory.name) / "in.rgb", Path(directory.name) / "out.rgb"
        for (h, w, oh, ow) in ((100, 130, 256, 320), (300, 500, 64, 96), (97, 211, 96, 224), (512, 512, 512, 512),
                               (33, 1000, 32, 320), (1000, 33, 224, 32), (64, 64, 256, 256), (1234, 777, 224, 128)):
            image = self.picture(h, w, h * w)
            image.tofile(source)
            self.assertEqual(run("resize", source, h, w, oh, ow, out).returncode, 0)
            actual = np.fromfile(out, np.uint8).reshape(oh, ow, 3)
            expected = np.asarray(Image.fromarray(image).resize((ow, oh), Image.BICUBIC))
            with self.subTest(size=(h, w), to=(oh, ow)):
                np.testing.assert_array_equal(actual, expected)

    def test_resizing_matches_pillow_for_many_shapes(self):
        # Pillow does the vertical pass first when the height shrinks by more than twice the width's shrinking, and
        # each pass is rounded to 8 bits, so shapes of every kind must agree, not only a few.
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        source, out = Path(directory.name) / "in.rgb", Path(directory.name) / "out.rgb"
        rng = np.random.default_rng(12)
        for case in range(60):
            h, w, oh, ow = (int(v) for v in rng.integers(16, 420, 4))
            image = self.picture(h, w, case)
            image.tofile(source)
            self.assertEqual(run("resize", source, h, w, oh, ow, out).returncode, 0)
            expected = np.asarray(Image.fromarray(image).resize((ow, oh), Image.BICUBIC))
            with self.subTest(size=(h, w), to=(oh, ow)):
                np.testing.assert_array_equal(np.fromfile(out, np.uint8).reshape(oh, ow, 3), expected)

    def test_smart_resize_agrees_with_the_reference(self):
        import vision_reference

        for h, w in ((192, 256), (100, 130), (30, 500), (9000, 9000), (48, 80), (1, 100), (4000, 3000), (720, 1280)):
            for low, high in ((MIN_PIXELS, MAX_PIXELS), (MIN_PIXELS, 1310720)):
                with self.subTest(size=(h, w), limits=(low, high)):
                    got = run("size", h, w, low, high)
                    self.assertEqual(got.returncode, 0)
                    self.assertEqual(tuple(map(int, got.stdout.split())), vision_reference.smart_resize(h, w, 32, low, high))
        self.assertNotEqual(run("size", 10, 3000, MIN_PIXELS, MAX_PIXELS).returncode, 0)

    def test_the_patches_are_the_image_processors(self):
        from transformers import AutoImageProcessor

        model = Path.home() / ".moirae/models/qwen3.8-27b"
        if not (model / "preprocessor_config.json").exists():
            self.skipTest("the Qwen3.8 preprocessor configuration is not installed")
        processor = AutoImageProcessor.from_pretrained(model, backend="pil")
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        source, out = Path(directory.name) / "in.rgb", Path(directory.name) / "out.f16"
        for h, w in ((192, 256), (100, 130), (30, 500), (333, 217), (1024, 768)):
            image = self.picture(h, w, h + w)
            image.tofile(source)
            result = run("prepare", source, h, w, MIN_PIXELS, MAX_PIXELS, out)
            self.assertEqual(result.returncode, 0, result.stderr)
            expected = processor(images=Image.fromarray(image), return_tensors="np")
            grid = expected["image_grid_thw"][0]
            with self.subTest(size=(h, w)):
                self.assertEqual(tuple(map(int, result.stdout.split())), (grid[1], grid[2]))
                actual = np.fromfile(out, np.float16).reshape(-1, 1536)
                np.testing.assert_array_equal(actual, expected["pixel_values"].astype(np.float16))


if __name__ == "__main__":
    unittest.main()
