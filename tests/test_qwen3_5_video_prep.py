"""The Qwen3.8 input frontend's video preprocessing (engines/qwen3.5/frontend/qwen3_5_video_prep.c) against the
NumPy reference (ananke/tools/qwen35_export/video_reference.py), which tests/test_qwen35_video.py in ananke checks
against Hugging Face's video processor: the same frames, sizes, time text and patches."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "ananke" / "tools" / "qwen35_export"))
import video_reference as reference  # noqa: E402

BINARY = ROOT / "build/test_qwen3_5_video_prep"


def run(*arguments):
    return subprocess.run([str(BINARY), *map(str, arguments)], capture_output=True, text=True, timeout=120)


@unittest.skipUnless(BINARY.exists(), "run `make test_qwen3_5_video_prep` to build the test binary")
class VideoPrepTests(unittest.TestCase):
    def test_the_frames_taken_are_the_references(self):
        rng = np.random.default_rng(3)
        cases = [(2, 24.0), (3, 30.0), (4, 30.0), (30, 30.0), (61, 30.0), (125, 25.0), (1000, 25.0), (100000, 30.0),
                 (90, 29.97), (7, 10.0), (46, 23.976)]
        cases += [(int(rng.integers(2, 5000)), float(rng.choice([10, 12, 15, 24, 25, 29.97, 30, 50, 59.94, 60])))
                  for _ in range(60)]
        for total, fps in cases:
            with self.subTest(total=total, fps=fps):
                result = run("sample", total, fps)
                self.assertEqual(result.returncode, 0)
                actual = [int(v) for v in result.stdout.split()]
                self.assertEqual(actual, reference.sample_indices(total, fps).tolist())

    def test_a_video_of_one_frame_is_refused(self):
        self.assertNotEqual(run("sample", 1, 30).returncode, 0)

    def test_the_time_text_is_the_references(self):
        for total, fps in ((30, 30.0), (125, 25.0), (7, 10.0), (3, 24.0), (500, 29.97), (91, 23.976)):
            with self.subTest(total=total, fps=fps):
                indices = reference.sample_indices(total, fps)
                expected = [reference.time_text(s) for s in reference.timestamps(indices, fps)]
                self.assertEqual(run("times", total, fps).stdout.split("\n")[:-1], expected)

    def test_the_frame_size_is_the_references(self):
        rng = np.random.default_rng(4)
        cases = [(4, 300, 400), (10, 360, 640), (4, 1080, 1920), (4, 64, 64), (6, 200, 2000), (3, 30, 500),
                 (2, 2160, 3840), (768, 1080, 1920), (400, 480, 480), (4, 1, 200), (4, 1, 201), (60, 33, 3300)]
        cases += [(int(rng.integers(2, 769)), int(rng.integers(16, 4000)), int(rng.integers(16, 4000))) for _ in range(150)]
        for frames, height, width in cases:
            with self.subTest(frames=frames, size=(height, width)):
                result = run("size", frames, height, width)
                try:
                    expected = reference.frame_size(frames, height, width)
                except ValueError:
                    self.assertNotEqual(result.returncode, 0)
                    continue
                self.assertEqual(result.returncode, 0)
                self.assertEqual(tuple(int(v) for v in result.stdout.split()), expected)

    def test_patches_of_a_pair_are_the_references(self):
        rng = np.random.default_rng(5)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        for height, width in ((32, 32), (64, 96), (128, 64), (96, 288)):
            with self.subTest(size=(height, width)):
                pair = rng.integers(0, 256, (2, height, width, 3), dtype=np.uint8)
                a, b, out = (Path(directory.name) / n for n in ("a.rgb", "b.rgb", "out.f16"))
                pair[0].tofile(a)
                pair[1].tofile(b)
                self.assertEqual(run("pair", a, b, height, width, out).returncode, 0)
                actual = np.fromfile(out, np.float16).reshape(-1, 1536)
                expected = reference.patchify(pair)[0].astype(np.float16)
                np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
