"""Pictures through the Qwen3.8 input frontend: `FS name SUB` names a file the gateway left under
<session>/images/incoming; the frontend decodes it, makes the processor's patches, puts the pad tokens in the
message, and writes <session>/images/<history index of the first pad>.patches for the backend.
Dummy datagram sockets stand in for the backend, so no weights are needed (only the vocabulary)."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import tempfile
import unittest

try:
    from PIL import Image
except ImportError:
    raise unittest.SkipTest("Pillow is required")

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build/qwen3.8-27b/q4_k_m"
REAL = Path(os.environ.get("MOIRAE_PATH") or Path.home() / ".moirae")
STX, ETX, SUB, FS, RS = (bytes([b]) for b in (2, 3, 0x1A, 0x1C, 0x1E))
ACK, NAK, CAN = b"\x06", b"\x15", b"\x18"
IMAGE_PAD = 248056


@unittest.skipUnless((BUILD / "qwen3_5_input_frontend").exists() and (REAL / "bin/qwen3.8-27b").exists(),
                     "build the Qwen3.8 frontends (make qwen3_5_all) and install the vocabulary")
class InputImageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.home = Path(tempfile.mkdtemp(prefix="ii-", dir="/tmp"))
        (cls.home / ".moirae").mkdir()
        (cls.home / ".moirae" / "bin").symlink_to(REAL / "bin")
        cls.env = dict(os.environ, HOME=str(cls.home), MOIRAE_PATH=str(cls.home / ".moirae"))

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

    def send(self, identifier, *segments):
        return subprocess.run([str(BUILD / "qwen3_5_input_frontend"), "--session-id", identifier, "--raw"],
                              input=STX + b"".join(segments) + ETX, env=self.env, capture_output=True, timeout=60)

    def history(self, path):
        meta = (path / "context.meta").read_bytes()
        end = struct.unpack_from("<Q", meta, 32)[0]
        return list(struct.unpack("<%dI" % end, (path / "history.tokens").read_bytes()[:4 * end]))

    def save(self, path, name, size, mode="RGB", color=(200, 30, 30)):
        Image.new(mode, size, color).save(path / "images" / "incoming" / name)

    def test_a_picture_becomes_pad_tokens_and_a_patch_file(self):
        identifier, path = self.session()
        self.save(path, "a.png", (300, 200), "RGBA", (255, 0, 0, 128))
        result = self.send(identifier, RS + b"look" + SUB, FS + b"a.png" + SUB)
        self.assertEqual(result.stdout, ACK, result.stderr.decode())
        history = self.history(path)
        first = history.index(IMAGE_PAD)
        patch_files = sorted((path / "images").glob("*.patches"))
        self.assertEqual([file.name for file in patch_files], [f"{first}.patches"])
        data = patch_files[0].read_bytes()
        self.assertEqual(data[:8], b"Q35IMG01")
        grid_t, grid_h, grid_w, values = struct.unpack("<4I", data[8:24])
        self.assertEqual((grid_t, values), (1, 1536))
        self.assertEqual(len(data), 32 + 2 * grid_t * grid_h * grid_w * values)
        pads = grid_h * grid_w // 4
        self.assertEqual(history[first:first + pads], [IMAGE_PAD] * pads)
        self.assertNotIn(IMAGE_PAD, history[first + pads:])
        self.assertFalse((path / "images" / "incoming" / "a.png").exists())

    def test_pictures_that_cannot_be_used_refuse_the_whole_message(self):
        identifier, path = self.session()
        incoming = path / "images" / "incoming"
        (incoming / "junk.png").write_bytes(b"not a picture")
        self.save(path, "thin.png", (300, 1))
        self.save(path, "wide.png", (5000, 10))
        (incoming / "link.png").symlink_to("/etc/hosts")
        for label, name in (("bytes that are not a picture", b"junk.png"), ("an aspect ratio beyond 200", b"thin.png"),
                            ("an aspect ratio beyond 200", b"wide.png"), ("a missing file", b"absent.png"),
                            ("a symbolic link", b"link.png"), ("a path", b"../x"), ("a hidden name", b".a"),
                            ("an empty name", b"")):
            with self.subTest(label):
                result = self.send(identifier, RS + b"look" + SUB, FS + name + SUB)
                self.assertEqual(result.stdout, CAN, result.stderr.decode())
                self.assertEqual(self.history(path), [])
        self.assertEqual(list((path / "images").glob("*.patches")), [])

    def test_a_message_the_backend_has_not_taken_leaves_no_second_patch_file(self):
        identifier, path = self.session()
        self.save(path, "a.png", (256, 256))
        self.save(path, "b.png", (256, 256))
        self.assertEqual(self.send(identifier, FS + b"a.png" + SUB).stdout, ACK)
        self.assertEqual(self.send(identifier, FS + b"b.png" + SUB).stdout, NAK)
        self.assertEqual(len(list((path / "images").glob("*.patches"))), 1)

    def test_pictures_are_resized_to_the_processors_grid(self):
        identifier, path = self.session()
        self.save(path, "big.png", (4000, 3000))  # beyond the default limit, so it is scaled down
        self.assertEqual(self.send(identifier, FS + b"big.png" + SUB).stdout, ACK)
        (file,) = (path / "images").glob("*.patches")
        grid_h, grid_w = struct.unpack("<2I", file.read_bytes()[12:20])
        self.assertLessEqual(grid_h * grid_w * 256, 1_310_720)
        self.assertEqual((grid_h % 2, grid_w % 2), (0, 0))


if __name__ == "__main__":
    unittest.main()
