"""Mamba-Codestral resets its history instead of filling it.

The backend saves its recurrent state once the history is half full, and the
next prompt then starts the history over. Replies must not change: a
conversation that resets must answer exactly like one that never does.

Needs the built Codestral binaries (`make codestral_all SAMPLING=-DMOIRAE_TEMPERATURE=0`
for greedy decoding) and the Q4_K_M weights under ~/.moirae. Run from the moirae directory:

    python3 tests/test_mamba_history_reset.py
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
import unittest

try:
    from tokenizers import Tokenizer
except ImportError:  # the reference tokenizer; without it the prompts cannot be built
    Tokenizer = None

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "mamba-codestral-7b"
BACKEND = BUILD / "q4_k_m" / "codestral_backend"
WEIGHTS = Path.home() / ".moirae" / "bin" / "mamba-codestral-7b" / "q4_k_m" / "granite_h_weights_aot.bin"
# Later turns depend on earlier ones, so a state that lost its past would answer differently.
TOKENIZER = Path.home() / ".moirae" / "models" / "mamba-codestral-7b" / "tokenizer.json"
QUESTIONS = ["My name is Ada and my favorite color is green.", "I live in Paris.", "What is my name?",
             "Where do I live?", "What is my favorite color?", "Say my name and my city."]
THRESHOLD = 40  # tokens; every prompt and reply is shorter, so every other turn resets


def wait_for(path, process=None, seconds=300):
    deadline = time.monotonic() + seconds
    while not path.exists():
        if process is not None and process.poll() is not None:
            raise AssertionError("%s exited before %s appeared" % (process.args[0], path.name))
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting for " + str(path))
        time.sleep(0.05)


@unittest.skipUnless(BACKEND.exists() and WEIGHTS.exists() and TOKENIZER.exists() and Tokenizer,
                     "needs the built Codestral backend, its Q4_K_M weights, tokenizer.json and `tokenizers`")
class HistoryResetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.home = Path(tempfile.mkdtemp(prefix="mm-", dir="/tmp"))  # Unix socket paths are short
        (cls.home / ".moirae").mkdir()
        for name in ("bin", "models", "weights"):
            source = Path.home() / ".moirae" / name
            if source.exists():
                (cls.home / ".moirae" / name).symlink_to(source)
        cls.tokenizer = Tokenizer.from_file(str(TOKENIZER))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.home, ignore_errors=True)

    def environment(self, threshold):
        env = dict(os.environ, HOME=str(self.home), MOIRAE_GRANITE_H_WEIGHTS=str(WEIGHTS),
                   MOIRAE_QWEN_MAX_GEN_TOKENS="16")
        env.pop("MOIRAE_HISTORY_CHECKPOINT_TOKENS", None)
        if threshold:
            env["MOIRAE_HISTORY_CHECKPOINT_TOKENS"] = str(threshold)
        return env

    def open_log(self, path):
        handle = open(path, "wb")
        self.addCleanup(handle.close)
        return handle

    def run_tool(self, name, *args):
        return subprocess.run([str(BUILD / ("codestral_" + name)), *args], cwd=ROOT, env=self.environment(0),
                              check=True, capture_output=True, text=True, timeout=120)

    def new_session(self):
        identifier = self.run_tool("session_create").stdout.strip()
        return identifier, self.home / ".moirae" / "session" / identifier

    def status(self, identifier):
        return self.run_tool("session_status", "--session-id", identifier).stdout

    def start(self, identifier, directory, threshold, stream, log, *backend_flags):
        env = self.environment(threshold)
        output = subprocess.Popen(
            [str(BUILD / "codestral_output_frontend"), "--session-id", identifier, "--no-color",
             *(["--stream"] if stream else [])],
            cwd=ROOT, env=env, stdout=self.open_log(log + ".out"), stderr=subprocess.DEVNULL)
        self.addCleanup(lambda: output.poll() is None and output.kill())
        wait_for(directory / "output.sock", output)
        backend = subprocess.Popen([str(BACKEND), "--session-id", identifier, *backend_flags], cwd=ROOT, env=env,
                                   stdout=self.open_log(log + ".log"), stderr=subprocess.STDOUT)
        self.addCleanup(lambda: backend.poll() is None and backend.kill())
        wait_for(directory / "backend.sock", backend)
        return output, backend

    def prompt(self, identifier, text, threshold, first=False):
        """Sends the Mistral instruct framing as token IDs, so the frontend's tokenizer is not involved."""
        ids = ([1] if first else []) + [3] + self.tokenizer.encode(text, add_special_tokens=False).ids + [4]
        frame = b"\x02" + b"".join(b"\x1f%d\x1a" % token for token in ids) + b"\x03"
        result = subprocess.run([str(BUILD / "codestral_input_frontend"), "--session-id", identifier, "--raw"],
                                input=frame, cwd=ROOT, env=self.environment(threshold), check=True,
                                capture_output=True, timeout=120)
        self.assertEqual(result.stdout[:1], b"\x06", result)

    def restarting_conversation(self, label, threshold):
        """A new backend per turn, so every reset is followed by a state reload."""
        identifier, directory = self.new_session()
        replies, logs = [], []
        for number, question in enumerate(QUESTIONS):
            log = str(self.home / ("%s-%d" % (label, number)))
            output, backend = self.start(identifier, directory, threshold, False, log, "--shutdown-on-complete")
            self.prompt(identifier, question, threshold, number == 0)
            self.assertEqual(backend.wait(timeout=600), 0, Path(log + ".log").read_text())
            output.wait(timeout=60)
            replies.append(Path(log + ".out").read_text())
            logs.append(Path(log + ".log").read_text())
        return identifier, directory, replies, logs

    def test_reset_conversation_answers_like_one_that_never_resets(self):
        control, _, expected, _ = self.restarting_conversation("control", 0)
        reset, directory, actual, logs = self.restarting_conversation("reset", THRESHOLD)
        self.assertGreater(len(set(expected)), 3, expected)  # the turns are not all answered alike
        self.assertEqual(actual, expected)
        self.assertRegex(self.status(control), r"reset 0 time")
        self.assertRegex(self.status(reset), r"reset [2-9] time")
        self.assertTrue((directory / "mamba.state").exists())
        # A restart after a reset resumes from the saved state instead of replaying a history it no longer has.
        self.assertTrue(any("Resumed from a saved state" in log for log in logs), logs)

    def test_one_backend_adopts_each_reset(self):
        results = {}
        for label, threshold in (("steady", 0), ("rewound", THRESHOLD)):
            identifier, directory = self.new_session()
            log = str(self.home / label)
            output, backend = self.start(identifier, directory, threshold, True, log)
            for number, question in enumerate(QUESTIONS, 1):
                self.prompt(identifier, question, threshold, number == 1)
                deadline = time.monotonic() + 300
                while len(re.findall("Generation complete", Path(log + ".log").read_text())) < number:
                    self.assertIsNone(backend.poll(), Path(log + ".log").read_text())
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.1)
            self.run_tool("shutdown", "--session-id", identifier)
            backend.wait(timeout=120)
            output.wait(timeout=60)
            results[label] = (Path(log + ".out").read_bytes(), self.status(identifier))
        self.assertEqual(results["rewound"][0], results["steady"][0])
        self.assertIn("reset 0 time", results["steady"][1])
        self.assertRegex(results["rewound"][1], r"reset [2-9] time")


if __name__ == "__main__":
    unittest.main()
