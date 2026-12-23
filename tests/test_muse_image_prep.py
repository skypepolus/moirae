"""Muse image preprocessing against Pillow Lanczos and the published formula."""

import math
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    from PIL import Image
except ImportError:
    raise unittest.SkipTest("Pillow is required")


ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "build/test_muse_image_prep"
PATCH = 14
MERGE = 2
TEMPORAL = 2
PATCH_VALUES = 3 * TEMPORAL * PATCH * PATCH
MEAN = np.asarray([0.5, 0.5, 0.5], dtype=np.float32)
STD = np.asarray([0.5, 0.5, 0.5], dtype=np.float32)


def run(*arguments):
    return subprocess.run(
        [str(BINARY), *map(str, arguments)],
        capture_output=True, text=True, timeout=120)


def smart_resize(height, width, max_tokens):
    ideal_h = height / (PATCH * MERGE)
    ideal_w = width / (PATCH * MERGE)
    if ideal_h * ideal_w > max_tokens:
        scale = math.sqrt(max_tokens / (ideal_h * ideal_w))
        ideal_h *= scale
        ideal_w *= scale
    candidates = []
    for grid_h in {math.floor(ideal_h), math.ceil(ideal_h)}:
        for grid_w in {math.floor(ideal_w), math.ceil(ideal_w)}:
            if grid_h >= 1 and grid_w >= 1 and grid_h * grid_w <= max_tokens:
                candidates.append((grid_h, grid_w))
    if not candidates:
        return [(1, 1)]
    errors = {
        grid: abs(grid[0] / grid[1] - height / width)
        for grid in candidates
    }
    best = min(errors.values())
    return [grid for grid, error in errors.items()
            if abs(error - best) < 1e-12]

def sample_frames(total_frames, source_fps, fps=2.0, max_frames=600):
    count = min(int(total_frames * fps / source_fps),
                max_frames, total_frames)
    count = max(TEMPORAL, count // TEMPORAL * TEMPORAL)
    count = min(count, total_frames)
    if count == total_frames:
        return list(range(total_frames))
    last = np.float32(total_frames - 1)
    step = np.float32(last / np.float32(max(count - 1, 1)))
    positions = np.arange(count, dtype=np.float32)
    values = np.where(
        positions < count // 2,
        step * positions,
        last - step * (np.float32(count - 1) - positions))
    return values.astype(np.int32).tolist()


@unittest.skipUnless(
    BINARY.exists(), "run `make test_muse_image_prep` to build the test binary")
class MuseImagePrepTests(unittest.TestCase):
    def picture(self, height, width, seed):
        rng = np.random.default_rng(seed)
        base = rng.integers(
            0, 256,
            (max(height // 8, 2), max(width // 8, 2), 3),
            dtype=np.uint8)
        smooth = np.asarray(
            Image.fromarray(base).resize((width, height), Image.BILINEAR))
        noise = rng.integers(-40, 41, smooth.shape)
        return np.clip(
            smooth.astype(np.int32) + noise, 0, 255).astype(np.uint8)

    def test_smart_resize_matches_muse_formula(self):
        for height, width in (
                (28, 28), (224, 448), (1080, 1920), (3000, 800),
                (800, 3000), (4096, 4096), (29, 57), (1, 100)):
            for max_tokens in (16, 256, 4096):
                expected = smart_resize(height, width, max_tokens)
                result = run("size", height, width, max_tokens)
                self.assertEqual(result.returncode, 0, result.stderr)
                pixels_h, pixels_w = map(int, result.stdout.split())
                self.assertIn(
                    (pixels_h // 28, pixels_w // 28), expected)

    def test_lanczos_resize_matches_pillow(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "in.rgb"
            output = Path(temporary) / "out.rgb"
            for height, width, out_h, out_w in (
                    (100, 130, 56, 84), (300, 500, 84, 112),
                    (97, 211, 56, 140), (320, 180, 56, 56),
                    (64, 64, 112, 112)):
                image = self.picture(height, width, height + width)
                image.tofile(source)
                result = run(
                    "resize", source, height, width,
                    out_h, out_w, output)
                self.assertEqual(result.returncode, 0, result.stderr)
                actual = np.fromfile(output, np.uint8).reshape(
                    out_h, out_w, 3)
                expected = np.asarray(
                    Image.fromarray(image).resize(
                        (out_w, out_h), Image.Resampling.LANCZOS))
                np.testing.assert_allclose(
                    actual.astype(np.int16), expected.astype(np.int16),
                    atol=2)

    def test_patch_layout_is_temporal_channel_y_x(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "in.rgb"
            output = Path(temporary) / "out.f16"
            height = width = 56
            image = self.picture(height, width, 56)
            image.tofile(source)
            result = run(
                "prepare", source, height, width, 4096, output)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(tuple(map(int, result.stdout.split())), (4, 4))
            actual = np.fromfile(output, dtype="<f2").reshape(
                -1, TEMPORAL, 3, PATCH, PATCH)
            expected = (
                image.astype(np.float32) / 255.0 - MEAN)
            expected /= STD
            for patch in range(16):
                block_y = patch // (MERGE * (width // PATCH // MERGE))
                block_x = (patch // MERGE) % (width // PATCH // MERGE)
                my = patch % MERGE // 1
                mx = patch % MERGE
                # The production order is by 2x2 block, y within the block,
                # then x. Derive from its loop directly.
                by = patch // (4 * (width // PATCH // MERGE))
                bx = (patch // 4) % (width // PATCH // MERGE)
                my = (patch % 4) // 2
                mx = patch % 2
                start_y = (by * MERGE + my) * PATCH
                start_x = (bx * MERGE + mx) * PATCH
                source_patch = expected[
                    start_y:start_y + PATCH,
                    start_x:start_x + PATCH, :]
                wanted = source_patch.transpose(2, 0, 1)
                np.testing.assert_allclose(
                    actual[patch, 0], wanted, rtol=0.0, atol=1e-3)
                np.testing.assert_array_equal(
                    actual[patch, 0], actual[patch, 1])

    def test_video_sampling_matches_muse_processor(self):
        for total, fps, target, maximum in (
                (2, 24.0, 2.0, 600),
                (3, 24.0, 2.0, 600),
                (48, 24.0, 2.0, 600),
                (125, 25.0, 2.0, 600),
                (1000, 29.97, 2.0, 300),
                (24000, 30.0, 1.5, 600)):
            result = run("sample", total, fps, target, maximum)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                list(map(int, result.stdout.split())),
                sample_frames(total, fps, target, maximum))

    def test_video_pair_keeps_distinct_temporal_slots(self):
        with tempfile.TemporaryDirectory() as temporary:
            first = Path(temporary) / "first.rgb"
            second = Path(temporary) / "second.rgb"
            output = Path(temporary) / "pair.f16"
            height = width = 56
            images = [
                self.picture(height, width, 101),
                self.picture(height, width, 102),
            ]
            images[0].tofile(first)
            images[1].tofile(second)
            result = run(
                "pair", first, second, height, width, output)
            self.assertEqual(result.returncode, 0, result.stderr)
            actual = np.fromfile(output, dtype="<f2").reshape(
                -1, TEMPORAL, 3, PATCH, PATCH)
            normalized = [
                ((image.astype(np.float32) / 255.0 - MEAN) /
                 STD)
                for image in images
            ]
            for patch in range(16):
                by = patch // 8
                bx = (patch // 4) % 2
                my = (patch % 4) // 2
                mx = patch % 2
                start_y = (by * MERGE + my) * PATCH
                start_x = (bx * MERGE + mx) * PATCH
                for temporal in range(TEMPORAL):
                    wanted = normalized[temporal][
                        start_y:start_y + PATCH,
                        start_x:start_x + PATCH, :].transpose(
                            2, 0, 1)
                    np.testing.assert_allclose(
                        actual[patch, temporal], wanted,
                        rtol=0.0, atol=1e-3)
            self.assertFalse(
                np.array_equal(actual[:, 0], actual[:, 1]))


if __name__ == "__main__":
    unittest.main()
