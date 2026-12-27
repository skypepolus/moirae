"""Videos through the Qwen3.8 input frontend: `FS name SUB` names a video the gateway left under
<session>/images/incoming; the frontend reads it with AVFoundation, samples and resizes the frames like the video
processor does, puts <|vision_start|><t seconds><|vision_start|><|video_pad|>...<|vision_end|>... in the message and
writes one patch file for the whole video. Dummy datagram sockets stand in for the backend, so no weights are
needed (only the vocabulary)."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import unittest

try:
    import numpy as np
    from PIL import Image
    from tokenizers import Tokenizer
except ImportError:
    raise unittest.SkipTest("numpy, Pillow and tokenizers are required")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "ananke" / "tools" / "qwen35_export"))
sys.path.insert(0, str(ROOT / "tests"))
import video_reference as reference  # noqa: E402
from test_qwen3_5_video_decode import synthetic_frame  # noqa: E402

BUILD = ROOT / "build/qwen3.8-27b/q4_k_m"
REAL = Path(os.environ.get("MOIRAE_PATH") or Path.home() / ".moirae")
MODEL = Path.home() / ".moirae/models/qwen3.8-27b"
STX, ETX, SUB, FS, RS = (bytes([b]) for b in (2, 3, 0x1A, 0x1C, 0x1E))
ACK, NAK, CAN = b"\x06", b"\x15", b"\x18"
VISION_START, VISION_END, VIDEO_PAD = 248053, 248054, 248057


def bicubic(frame, height, width):
    return np.asarray(Image.fromarray(frame).resize((width, height), Image.BICUBIC))


@unittest.skipUnless((BUILD / "qwen3_5_input_frontend").exists() and (REAL / "bin/qwen3.8-27b").exists()
                     and (MODEL / "tokenizer.json").exists(),
                     "build the Qwen3.8 frontends (make qwen3_5_all) and install the vocabulary and tokenizer")
class InputVideoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.home = Path(tempfile.mkdtemp(prefix="iv-", dir="/tmp"))
        (cls.home / ".moirae").mkdir()
        (cls.home / ".moirae" / "bin").symlink_to(REAL / "bin")
        cls.env = dict(os.environ, HOME=str(cls.home), MOIRAE_PATH=str(cls.home / ".moirae"))
        cls.tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
        try:
            subprocess.run(["xcrun", "--sdk", "macosx", "clang", "-fobjc-arc", "-O1", str(ROOT / "tests/make_test_video.m"),
                            "-framework", "AVFoundation", "-framework", "CoreMedia", "-framework", "CoreVideo",
                            "-framework", "Foundation", "-o", str(cls.home / "make_test_video")],
                           check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError) as error:
            raise unittest.SkipTest("the video toolchain is not available: %s" % error)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.home, ignore_errors=True)

    def session(self):
        identifier = subprocess.run([str(BUILD / "qwen3_5_session_create")], env=self.env, check=True,
                                    capture_output=True, text=True).stdout.strip()
        path = self.home / ".moirae" / "session" / identifier
        for name in ("backend.sock", "output.sock"):
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            sock.bind(str(path / name))
            self.addCleanup(sock.close)
        (path / "images" / "incoming").mkdir(parents=True, mode=0o700)
        return identifier, path

    def send(self, identifier, *segments, **env):
        return subprocess.run([str(BUILD / "qwen3_5_input_frontend"), "--session-id", identifier, "--raw"],
                              input=STX + b"".join(segments) + ETX, env=dict(self.env, **env), capture_output=True,
                              timeout=120)

    def history(self, path):
        meta = (path / "context.meta").read_bytes()
        end = struct.unpack_from("<Q", meta, 32)[0]
        return list(struct.unpack("<%dI" % end, (path / "history.tokens").read_bytes()[:4 * end]))

    def video(self, path, name, width, height, fps, frames):
        run = subprocess.run([str(self.home / "make_test_video"), str(path / "images" / "incoming" / name), str(width),
                              str(height), str(fps), str(frames)], capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr)

    def expected_tokens(self, total, fps, height, width, **options):
        """The prompt tokens of a video as Hugging Face's processor writes them."""
        indices = reference.sample_indices(total, fps)
        new_height, new_width = reference.frame_size(len(indices), height, width)
        pads = (new_height // 32) * (new_width // 32)
        tokens = [VISION_START]
        for seconds in reference.timestamps(indices, fps):
            tokens += self.tokenizer.encode(reference.time_text(seconds), add_special_tokens=False).ids
            tokens += [VISION_START] + [VIDEO_PAD] * pads + [VISION_END]
        return tokens + [VISION_END], (len(indices) + 1) // 2, new_height, new_width

    def test_a_video_becomes_timed_groups_of_pad_tokens_and_one_patch_file(self):
        identifier, path = self.session()
        self.video(path, "clip", 160, 96, 24, 48)  # two seconds
        result = self.send(identifier, RS + b"watch" + SUB, FS + b"clip" + SUB)
        self.assertEqual(result.stdout, ACK, result.stderr.decode())
        expected, groups, grid_h, grid_w = self.expected_tokens(48, 24.0, 96, 160)
        history = self.history(path)
        start = history.index(expected[0])
        self.assertEqual(history[start:start + len(expected)], expected)
        first_pad = history.index(VIDEO_PAD)
        (file,) = (path / "images").glob("*.patches")
        self.assertEqual(file.name, f"{first_pad}.patches")
        data = file.read_bytes()
        self.assertEqual(data[:8], b"Q35IMG01")
        grid_t, got_h, got_w, values = struct.unpack("<4I", data[8:24])
        self.assertEqual((grid_t, got_h, got_w, values), (groups, grid_h // 16, grid_w // 16, 1536))
        self.assertEqual(len(data), 32 + 2 * grid_t * got_h * got_w * values)
        self.assertFalse((path / "images" / "incoming" / "clip").exists())

    def test_the_patches_are_those_of_the_decoded_frames(self):
        identifier, path = self.session()
        self.video(path, "clip", 160, 96, 24, 48)
        self.assertEqual(self.send(identifier, FS + b"clip" + SUB).stdout, ACK)
        indices = reference.sample_indices(48, 24.0)
        frames = np.stack([synthetic_frame(i, 48, 160, 96) for i in indices])
        patches, (grid_h, grid_w), _ = reference.prepare(frames, indices, 24.0, bicubic)
        (file,) = (path / "images").glob("*.patches")
        got = np.frombuffer(file.read_bytes()[32:], np.float16).astype(np.float32).reshape(patches.shape)
        # The video is lossy, so the frames are only close.
        self.assertLess(np.abs(got - patches).mean(), 0.06)
        # Groups differ from each other: the square moves.
        self.assertGreater(np.abs(got[0] - got[-1]).mean(), 0.01)

    def test_an_odd_number_of_frames_repeats_the_last_one(self):
        identifier, path = self.session()
        self.video(path, "clip", 128, 64, 24, 60)  # 2.5 seconds: five frames at 2 per second
        self.assertEqual(self.send(identifier, FS + b"clip" + SUB).stdout, ACK)
        expected, groups, _, _ = self.expected_tokens(60, 24.0, 64, 128)
        self.assertEqual(groups, 3)
        self.assertIn(expected, [self.history(path)[i:i + len(expected)] for i in range(len(self.history(path)))])
        (file,) = (path / "images").glob("*.patches")
        got = np.frombuffer(file.read_bytes()[32:], np.float16).reshape(groups, -1, 3, 2, 256)
        np.testing.assert_array_equal(got[-1][:, :, 0], got[-1][:, :, 1])
        self.assertFalse(np.array_equal(got[0][:, :, 0], got[0][:, :, 1]))

    def test_the_sampling_can_be_set(self):
        identifier, path = self.session()
        self.video(path, "clip", 128, 64, 24, 48)
        self.assertEqual(self.send(identifier, FS + b"clip" + SUB, MOIRAE_QWEN_VIDEO_FPS="1",
                                   MOIRAE_QWEN_VIDEO_MAX_FRAMES="4").stdout, ACK)
        (file,) = (path / "images").glob("*.patches")
        self.assertEqual(struct.unpack("<I", file.read_bytes()[8:12])[0], 2)  # four frames, two groups

    def test_files_that_are_not_videos_refuse_the_whole_message(self):
        identifier, path = self.session()
        incoming = path / "images" / "incoming"
        (incoming / "junk").write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"junk" * 100)
        self.video(path, "single", 64, 64, 24, 1)
        for label, name in (("garbage that starts like a movie", b"junk"), ("a video of one frame", b"single")):
            with self.subTest(label):
                result = self.send(identifier, RS + b"look" + SUB, FS + name + SUB)
                self.assertEqual(result.stdout, CAN, result.stderr.decode())
                self.assertEqual(self.history(path), [])
        self.assertEqual(list((path / "images").glob("*.patches")), [])

    def test_a_video_and_a_picture_in_one_message(self):
        identifier, path = self.session()
        self.video(path, "clip", 128, 64, 24, 48)
        Image.new("RGB", (256, 256), (10, 200, 10)).save(path / "images" / "incoming" / "a.png")
        self.assertEqual(self.send(identifier, FS + b"a.png" + SUB, RS + b"and" + SUB, FS + b"clip" + SUB).stdout, ACK)
        history = self.history(path)
        self.assertIn(248056, history)
        self.assertIn(VIDEO_PAD, history)
        self.assertEqual(len(list((path / "images").glob("*.patches"))), 2)


if __name__ == "__main__":
    unittest.main()
