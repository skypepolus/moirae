"""The Qwen3.8 input frontend's video decoder (engines/qwen3.5/frontend/qwen3_5_video_decode.m): the frames
AVFoundation gives for small H.264 videos written by tests/make_test_video.m, whose content is known."""
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "build/test_qwen3_5_video_decode"


def synthetic_frame(i, frames, width, height):
    """The frame tests/make_test_video.m writes, as RGB."""
    side, top = height // 4, height // 3
    left = (i * (width - side)) // (frames - 1)
    y, x = np.mgrid[0:height, 0:width]
    inside = (x >= left) & (x < left + side) & (y >= top) & (y < top + side)
    blue = np.where(inside, 255 - i * 255 // frames, y * 200 // height)
    green = np.where(inside, i * 255 // frames, x * 200 // width)
    red = np.where(inside, 230, 40)
    return np.stack([red, green, blue], axis=-1).astype(np.uint8)


@unittest.skipUnless(BINARY.exists(), "run `make test_qwen3_5_video_decode` to build the test binary")
class VideoDecodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        try:
            subprocess.run(["xcrun", "--sdk", "macosx", "clang", "-fobjc-arc", "-O1", str(ROOT / "tests/make_test_video.m"),
                            "-framework", "AVFoundation", "-framework", "CoreMedia", "-framework", "CoreVideo",
                            "-framework", "Foundation", "-o", str(root / "make_test_video")],
                           check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError) as error:
            raise unittest.SkipTest("the video toolchain is not available: %s" % error)
        cls.root = root

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def make(self, name, width, height, fps, frames, turn=0):
        # No extension, as the gateway leaves its files.
        path = self.root / name
        run = subprocess.run([str(self.root / "make_test_video"), str(path), str(width), str(height), str(fps),
                              str(frames), str(turn)], capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr)
        return path

    def decode(self, path, height, width, indices):
        out = self.root / "frames.rgb"
        run = subprocess.run([str(BINARY), "frames", str(path), str(height), str(width), str(out), *map(str, indices)],
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr)
        return np.fromfile(out, np.uint8).reshape(len(indices), height, width, 3)

    def info(self, path):
        run = subprocess.run([str(BINARY), "info", str(path)], capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr)
        w, h, n, fps = run.stdout.split()
        return int(w), int(h), int(n), float(fps)

    def test_the_size_frame_count_and_rate_are_read(self):
        path = self.make("a", 160, 96, 24, 48)
        width, height, frames, fps = self.info(path)
        self.assertEqual((width, height, frames), (160, 96, 48))
        self.assertAlmostEqual(fps, 24.0, delta=0.5)

    def test_frames_are_the_ones_asked_for(self):
        path = self.make("b", 160, 96, 24, 48)
        indices = [0, 11, 23, 47]
        frames = self.decode(path, 96, 160, indices)
        for got, i in zip(frames, indices):
            expected = synthetic_frame(i, 48, 160, 96).astype(int)
            self.assertLess(np.abs(got.astype(int) - expected).mean(), 8.0, f"frame {i}")
            wrong = synthetic_frame((i + 20) % 48, 48, 160, 96).astype(int)
            self.assertLess(np.abs(got.astype(int) - expected).mean(), np.abs(got.astype(int) - wrong).mean())

    def test_frames_are_resized(self):
        path = self.make("c", 160, 96, 24, 20)
        frames = self.decode(path, 64, 96, [3, 4, 4, 19])
        self.assertEqual(frames.shape, (4, 64, 96, 3))
        np.testing.assert_array_equal(frames[1], frames[2])  # a repeated index is the same frame

    def test_a_turned_video_is_shown_upright(self):
        path = self.make("d", 160, 96, 24, 24, 90)
        width, height, frames, _ = self.info(path)
        self.assertEqual((width, height, frames), (96, 160, 24))
        got = self.decode(path, 160, 96, [12])[0].astype(int)
        upright = np.rot90(synthetic_frame(12, 24, 160, 96), k=-1).astype(int)  # a quarter turn clockwise
        self.assertLess(np.abs(got - upright).mean(), 10.0)

    def test_what_is_not_a_video_is_refused(self):
        junk = self.root / "junk"
        junk.write_bytes(b"not a video" * 100)
        run = subprocess.run([str(BINARY), "info", str(junk)], capture_output=True, text=True, timeout=60)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("not a video", run.stderr)

    def test_a_video_of_one_frame_is_refused(self):
        path = self.make("e", 64, 64, 24, 1)
        run = subprocess.run([str(BINARY), "info", str(path)], capture_output=True, text=True, timeout=60)
        self.assertNotEqual(run.returncode, 0)


if __name__ == "__main__":
    unittest.main()
