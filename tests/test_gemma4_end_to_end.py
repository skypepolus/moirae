"""End-to-end Gemma 4 31B chat test (Step 3b).

Drives the real frontends and the greedy Q4_K_M backend: session
create, backend, output frontend, input frontend --prompt, then checks
that a reply is printed and exactly MAX_GEN_TOKENS tokens were
appended to the session history. Skips cleanly without the built
binaries, the Q4_K_M AOT, or the vocab AOT.
"""

import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "gemma-4-31b"
Q4_CLI_DIR = ROOT / "build" / "gemma-4-31b" / "q4_k_m"
Q4_AOT = Path(os.environ.get("GEMMA4_Q4_K_M_AOT", "/tmp/gemma4-31B-it-q4_k_m.aot"))
VOCAB_AOT = Path(os.environ.get("GEMMA4_VOCAB_AOT",
                                "/tmp/gemma4-31B-it_vocab_aot.bin"))
MAX_GEN_TOKENS = 6


class GemmaEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        required = [BUILD / "gemma4_input_frontend", BUILD / "gemma4_output_frontend",
                    BUILD / "gemma4_session_create", Q4_CLI_DIR / "gemma4_backend_greedy"]
        if not all(p.is_file() for p in required):
            raise unittest.SkipTest("Gemma frontends/backend are not built")
        if not Q4_AOT.is_file() or not VOCAB_AOT.is_file():
            raise unittest.SkipTest("Gemma Q4_K_M AOT or vocab AOT not present")
        cls.home = Path(tempfile.mkdtemp(prefix="ge-", dir="/tmp"))
        cls.prefix = cls.home / ".moirae"
        vocab_dir = cls.prefix / "bin" / "gemma-4-31b"
        vocab_dir.mkdir(parents=True)
        os.symlink(VOCAB_AOT, vocab_dir / "gemma_vocab_aot.bin")
        cls.env = dict(os.environ, HOME=str(cls.home), MOIRAE_PATH=str(cls.prefix))

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.home, ignore_errors=True)

    def test_prompt_produces_a_reply(self):
        session_id = subprocess.run(
            [str(BUILD / "gemma4_session_create")], env=self.env,
            capture_output=True, text=True, check=True).stdout.strip()

        backend_env = dict(self.env, MOIRAE_GEMMA4_WEIGHTS=str(Q4_AOT),
                           MOIRAE_GEMMA4_MAX_GEN_TOKENS=str(MAX_GEN_TOKENS))
        backend = subprocess.Popen(
            [str(Q4_CLI_DIR / "gemma4_backend_greedy"), "--session-id", session_id],
            env=backend_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        output = subprocess.Popen(
            [str(BUILD / "gemma4_output_frontend"), "--session-id", session_id,
             "--once", "--no-color"],
            env=self.env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            # Wait for both sockets before submitting (the input frontend
            # probes both before appending the prompt).
            deadline = time.time() + 90
            while time.time() < deadline:
                if (self.prefix / "session" / session_id / "backend.sock").exists() and \
                   (self.prefix / "session" / session_id / "output.sock").exists():
                    break
                time.sleep(0.1)
            self.assertTrue((self.prefix / "session" / session_id / "backend.sock").exists(),
                            "backend did not bind its socket")
            self.assertTrue((self.prefix / "session" / session_id / "output.sock").exists(),
                            "output frontend did not bind its socket")

            result = subprocess.run(
                [str(BUILD / "gemma4_input_frontend"), "--session-id", session_id,
                 "--prompt", "What is 2 plus 2?"],
                env=self.env, capture_output=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertEqual(result.stdout, b"\x06", "expected ACK")

            reply, _ = output.communicate(timeout=120)
        finally:
            if backend.poll() is None:
                backend.terminate()
            backend.wait(timeout=30)

        self.assertIn(b"\x02", reply, "reply should start with STX (ECHO_BEGIN)")
        self.assertIn(b"\x17", reply, "reply should end with ETB (ECHO_TRUNCATED)")

        history = (self.prefix / "session" / session_id / "history.tokens").read_bytes()
        import struct
        end = struct.unpack_from("<Q", (self.prefix / "session" / session_id
                                        / "context.meta").read_bytes(), 32)[0]
        self.assertGreaterEqual(end, MAX_GEN_TOKENS)
        # The generated tokens are the last MAX_GEN_TOKENS history entries
        # and none of them is the EOS token (the reply was truncated, not ended).
        generated = struct.unpack("<%dI" % MAX_GEN_TOKENS,
                                  history[4 * (end - MAX_GEN_TOKENS):4 * end])
        self.assertNotIn(1, generated)


if __name__ == "__main__":
    unittest.main()