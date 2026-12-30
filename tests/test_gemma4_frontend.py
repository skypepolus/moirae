"""Step 3b tests for the Gemma 4 31B frontends.

1. The generated control-token table: recognition and print framing.
2. The input frontend tokenizes a prompt into exactly the canonical
   Gemma 4 template sequence (BOS, user turn, model turn with an empty
   thought channel), checked against the reference tokenizer.

Both skip cleanly when the built frontends or the vocab AOT are absent.
Override paths with GEMMA4_FRONTEND_DIR and GEMMA4_VOCAB_AOT.
"""

import os
import socket
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = Path(os.environ.get(
    "GEMMA4_FRONTEND_DIR", ROOT / "build" / "gemma-4-31b"))
VOCAB_AOT = Path(os.environ.get("GEMMA4_VOCAB_AOT",
                                "/tmp/gemma4-31B-it_vocab_aot.bin"))
TOKENIZER_JSON = Path("/tmp/gemma4-31B-it/tokenizer.json")
TEXT = "What is 2 plus 2?"


def _tokenize(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False).ids


class GemmaTokensTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        binary = Path(tempfile.mkdtemp(prefix="gt-")) / "test_gemma4_tokens"
        result = subprocess.run(
            ["xcrun", "--sdk", "macosx", "clang", "-Wall", "-O2",
             "-I./include", "-I../ananke/include", "-Iengines/qwen2.5/frontend",
             str(ROOT / "tests/test_gemma4_tokens.c"),
             str(ROOT / "engines/gemma-4-31b/frontend/gemma_tokens.c"),
             "-o", str(binary)],
            cwd=ROOT, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            raise unittest.SkipTest(f"token unit test does not build:\n{result.stderr}")
        cls.binary = binary

    def test_control_tokens(self):
        result = subprocess.run([str(self.binary)], capture_output=True, text=True,
                                timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)


class GemmaInputFrontendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (FRONTEND_DIR / "gemma4_input_frontend").is_file() or \
           not (FRONTEND_DIR / "gemma4_session_create").is_file():
            raise unittest.SkipTest("Gemma frontends are not built")
        if not VOCAB_AOT.is_file() or not TOKENIZER_JSON.is_file():
            raise unittest.SkipTest("Gemma vocab AOT / tokenizer.json not present")
        try:
            from tokenizers import Tokenizer
        except ImportError:
            raise unittest.SkipTest("tokenizers package not available")
        cls.tokenizer = Tokenizer.from_file(str(TOKENIZER_JSON))

        # Stage a private moirae prefix with the vocab AOT in place.
        cls.home = Path(tempfile.mkdtemp(prefix="gf-", dir="/tmp"))
        cls.prefix = cls.home / ".moirae"
        vocab_dir = cls.prefix / "bin" / "gemma-4-31b"
        vocab_dir.mkdir(parents=True)
        os.symlink(VOCAB_AOT, vocab_dir / "gemma_vocab_aot.bin")
        cls.env = dict(os.environ, HOME=str(cls.home), MOIRAE_PATH=str(cls.prefix))

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.home, ignore_errors=True)

    def test_prompt_tokenizes_to_canonical_template(self):
        created = subprocess.run(
            [str(FRONTEND_DIR / "gemma4_session_create")], env=self.env,
            capture_output=True, text=True, check=True).stdout.strip()
        session_dir = self.prefix / "session" / created
        sockets = []
        for name in ("backend.sock", "output.sock"):
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            sock.bind(str(session_dir / name))
            sockets.append(sock)
        try:
            result = subprocess.run(
                [str(FRONTEND_DIR / "gemma4_input_frontend"), "--session-id", created,
                 "--prompt", TEXT],
                env=self.env, capture_output=True, timeout=60)
        finally:
            for sock in sockets:
                sock.close()
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        self.assertEqual(result.stdout, b"\x06", "expected ACK")

        raw = (session_dir / "history.tokens").read_bytes()
        tokens = [int.from_bytes(raw[i:i + 4], "little") for i in range(0, len(raw), 4)]
        while tokens and tokens[-1] == 0:
            tokens.pop()

        expected = (
            [2]                                    # <bos>
            + [105]                                # <|turn>
            + _tokenize(self.tokenizer, f"user\n{TEXT}")
            + [106, *_tokenize(self.tokenizer, "\n")]  # <turn|> + newline
            + [105]                                # <|turn>
            + _tokenize(self.tokenizer, "model\n")
            + [100]                                # <|channel>
            + _tokenize(self.tokenizer, "thought\n")
            + [101]                                # <channel|>
        )
        self.assertEqual(tokens, expected)


if __name__ == "__main__":
    unittest.main()