"""Qwen3.8 (Gated DeltaNet and attention layers) resumes from a checkpoint after a restart.

The backend (unless MOIRAE_QWEN_CHECKPOINT=0) keeps its key/value cache in <session>/attention.kv and, every few thousand
tokens and when it stops, writes the recurrent state to <session>/mamba.state once the cache is on disk. A restarted
backend resumes at that point instead of replaying the whole history. Resuming must change nothing: a conversation whose
backend is restarted (or killed) before every turn must produce exactly the history of one backend that serves all of it.
(A replay is not that reference: it batches the earlier tokens differently, and a near-tied logit can then change a
greedy token.) The backend has to be built greedy (`make test_qwen3_5_checkpoint` does it).

Needs the built binaries and the Q4_K_M weights of Qwen3.8-27B under ~/.moirae; without them the tests are skipped. Run
from the moirae directory:

    make test_qwen3_5_checkpoint
"""
from __future__ import annotations

import os
import ctypes
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get("MOIRAE_PATH") or Path.home() / ".moirae") / "bin"
KIVI = os.environ.get("QWEN35_TEST_KIVI") == "1"
ENGINE = dict(build="qwen3.8-27b-512k-kivi8-g128" if KIVI else "qwen3.8-27b",
              prefix="qwen3_5", weights="qwen3.8-27b")
# Later turns depend on earlier ones, so a state or cache that lost its past answers differently.
QUESTIONS = ["My name is Ada and my favorite color is green.", "I live in Paris.", "What is my name?",
             "Where do I live?", "What is my favorite color?", "Say my name and my city."]
INTERVAL = 40  # tokens between checkpoints; every prompt and reply is shorter, so most turns checkpoint
END_OFFSET = 32  # byte offset of end_offset in context.meta


def wait_until(condition, process, description, seconds=600, detail=None):
    deadline = time.monotonic() + seconds
    while not condition():
        if process.poll() is not None and not condition():
            raise AssertionError("%s exited before %s\n%s" % (Path(process.args[0]).name, description,
                                                              detail() if detail else ""))
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting for " + description)
        time.sleep(0.05)


class Qwen35CheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.home = Path(tempfile.mkdtemp(prefix="qc-", dir="/tmp"))  # Unix socket paths are short
        (cls.home / ".moirae").mkdir()
        for name in ("bin", "models", "weights"):
            source = MODELS.parent / name
            if source.exists():
                (cls.home / ".moirae" / name).symlink_to(source)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.home, ignore_errors=True)

    def build(self, engine):
        # Each precision has its own tools, built with its context limit beside its backend.
        return ROOT / "build" / engine["build"] / "q4_k_m"

    def backend(self, engine):
        return self.build(engine) / (engine["prefix"] + "_backend")

    def weights(self, engine):
        return MODELS / engine["weights"] / "q4_k_m" / "qwen3_5_weights_aot.bin"

    def environment(self, engine, interval):
        env = dict(os.environ, HOME=str(self.home), MOIRAE_PATH=str(self.home / ".moirae"),
                   MOIRAE_QWEN3_5_WEIGHTS=str(self.weights(engine)), MOIRAE_QWEN_MAX_GEN_TOKENS="16")
        env.pop("MOIRAE_HISTORY_CHECKPOINT_TOKENS", None)
        # On by default; the control and the reference turn it off.
        env["MOIRAE_QWEN_CHECKPOINT"] = "1" if interval else "0"
        if interval:
            env["MOIRAE_HISTORY_CHECKPOINT_TOKENS"] = str(interval)
        return env

    def tool(self, engine, name, *args, interval=0):
        run = subprocess.run([str(self.build(engine) / (engine["prefix"] + "_" + name)), *args], cwd=ROOT,
                             env=self.environment(engine, interval), capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, "%s failed:\n%s%s" % (name, run.stdout, run.stderr))
        return run

    def history(self, directory):
        meta = (directory / "context.meta").read_bytes()
        end = struct.unpack_from("<Q", meta, END_OFFSET)[0]
        data = (directory / "history.tokens").read_bytes()[:end * 4]
        return list(struct.unpack("<%dI" % end, data))

    def turn(self, engine, identifier, directory, question, interval, crash, log):
        env = self.environment(engine, interval)
        output = subprocess.Popen(
            [str(self.build(engine) / (engine["prefix"] + "_output_frontend")), "--session-id", identifier,
             "--no-color"], cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(lambda: output.poll() is None and output.kill())
        wait_until(lambda: (directory / "output.sock").exists(), output, "the output socket", seconds=60)
        flags = [] if crash else ["--shutdown-on-complete"]
        with open(log, "wb") as handle:
            backend = subprocess.Popen([str(self.backend(engine)), "--session-id", identifier, *flags], cwd=ROOT,
                                       env=env, stdout=handle, stderr=subprocess.STDOUT)
            self.addCleanup(lambda: backend.poll() is None and backend.kill())
            text = lambda: Path(log).read_text(errors="replace")  # noqa: E731
            wait_until(lambda: "Active. Listening" in text(), backend, "the backend to be ready", detail=text)
            self.tool(engine, "input_frontend", "--session-id", identifier, "--prompt", question, interval=interval)
            if crash:
                wait_until(lambda: "Generation complete" in text(), backend, "the reply")
                backend.kill()  # the reply and its checkpoint are done; nothing runs after this
                backend.wait(timeout=60)
                (directory / "backend.sock").unlink(missing_ok=True)
            else:
                self.assertEqual(backend.wait(timeout=600), 0, text())
        output.terminate()
        output.wait(timeout=60)
        for name in ("backend.sock", "output.sock"):  # a killed process cannot remove its own socket
            (directory / name).unlink(missing_ok=True)
        return text()

    def conversation(self, engine, interval, crash):
        identifier = self.tool(engine, "session_create").stdout.strip()
        directory = self.home / ".moirae" / "session" / identifier
        logs = [self.turn(engine, identifier, directory, question, interval, crash,
                          str(self.home / ("%s-%d-%d-%s" % (engine["prefix"], interval, crash, number))))
                for number, question in enumerate(QUESTIONS)]
        return directory, self.history(directory), logs

    def persistent(self, engine):
        """The history of one backend that serves the whole conversation: nothing is replayed or reloaded.

        It is the right reference for a resume. A replay batches the earlier tokens differently, and on a
        model with near-tied logits (Granite-H) that alone can change a greedy token.
        """
        identifier = self.tool(engine, "session_create").stdout.strip()
        directory = self.home / ".moirae" / "session" / identifier
        env = self.environment(engine, 0)
        output = subprocess.Popen(
            [str(self.build(engine) / (engine["prefix"] + "_output_frontend")), "--session-id", identifier,
             "--no-color"], cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(lambda: output.poll() is None and output.kill())
        wait_until(lambda: (directory / "output.sock").exists(), output, "the output socket", seconds=60)
        log = self.home / ("%s-persistent.log" % engine["prefix"])
        with open(log, "wb") as handle:
            backend = subprocess.Popen([str(self.backend(engine)), "--session-id", identifier], cwd=ROOT, env=env,
                                       stdout=handle, stderr=subprocess.STDOUT)
            self.addCleanup(lambda: backend.poll() is None and backend.kill())
            text = lambda: log.read_text(errors="replace")  # noqa: E731
            wait_until(lambda: "Active. Listening" in text(), backend, "the backend to be ready", detail=text)
            for number, question in enumerate(QUESTIONS, 1):
                self.tool(engine, "input_frontend", "--session-id", identifier, "--prompt", question)
                wait_until(lambda: text().count("Generation complete") >= number, backend, "the reply", detail=text)
            history = self.history(directory)
            backend.kill()
            backend.wait(timeout=60)
        output.kill()
        output.wait(timeout=60)
        return history

    @staticmethod
    def prefilled(log):
        found = re.findall(r"Pre-fill complete: (\d+) tokens", log)
        return int(found[-1]) if found else None

    def assert_context_log(self, log):
        prefill = re.search(
            r"Pre-fill complete: \d+ tokens .*?context: (\d+)/(\d+) tokens", log)
        generation = re.search(
            r"Generation complete: (\d+) tokens .*?context: (\d+)/(\d+) tokens", log)
        self.assertIsNotNone(prefill, log)
        self.assertIsNotNone(generation, log)
        prefill_context, context_limit = map(int, prefill.groups())
        generated, final_context, generation_limit = map(int, generation.groups())
        self.assertEqual(context_limit, generation_limit)
        self.assertEqual(final_context, prefill_context + generated)

    def test_qwen3_8_resumes_with_the_same_history(self):
        engine = ENGINE
        if not (self.backend(engine).exists() and self.weights(engine).exists()
                and (self.build(engine) / "qwen3_5_input_frontend").exists()):
            self.skipTest("needs the built Qwen3.8 backend and tools, and the Q4_K_M weights")
        expected = self.persistent(engine)
        self.assertGreater(len(expected), 100)
        # Without checkpoints every restart replays the history and leaves no cache behind.
        control_directory, _, control_logs = self.conversation(engine, 0, False)
        self.assertFalse((control_directory / "attention.kv").exists(), "a cache with no checkpoint is removed")
        self.assertFalse(any("Resumed" in log for log in control_logs))
        for crash in (False, True):
            with self.subTest(killed=crash):
                directory, actual, logs = self.conversation(engine, INTERVAL, crash)
                self.assertEqual(actual, expected)
                self.assertTrue((directory / "mamba.state").exists())
                self.assertTrue((directory / "attention.kv").exists())
                # The cache is on the disk, not only in the page cache: the GPU wrote it, and msync does not write
                # pages that only the GPU touched (the file was left empty), so the backend writes the rows itself.
                covers = struct.unpack_from("<Q", (directory / "mamba.state").read_bytes(), 24)[0]
                written = (directory / "attention.kv").stat().st_blocks * 512
                if KIVI:
                    groups = covers // 128
                    expected_bytes = 8 + (2 * groups - 1) * 16 * 8 * 16896 if groups else 8
                    self.assertEqual((directory / "attention.kv").stat().st_size, expected_bytes)
                    self.assertGreaterEqual(written, expected_bytes)
                else:
                    self.assertGreaterEqual(written, 0.9 * 32 * covers * 2048, (covers, written))
                resumed = [log for log in logs if "Resumed from a saved state" in log]
                self.assertGreaterEqual(len(resumed), 3, logs)
                for log in logs:
                    self.assert_context_log(log)
                # The last turn replays nothing but its own prompt, where the control replays all of it.
                self.assertLess(self.prefilled(logs[-1]), self.prefilled(control_logs[-1]) // 2, logs[-1])

    def test_in_process_checkpoint_rolls_back_one_rejected_turn(self):
        engine = ENGINE
        if not (self.backend(engine).exists() and self.weights(engine).exists()
                and (self.build(engine) / "qwen3_5_input_frontend").exists()):
            self.skipTest("needs the built Qwen3.8 backend and tools, and the Q4_K_M weights")
        identifier = self.tool(engine, "session_create").stdout.strip()
        directory = self.home / ".moirae" / "session" / identifier
        env = self.environment(engine, 1)
        output = subprocess.Popen(
            [str(self.build(engine) / "qwen3_5_output_frontend"), "--session-id",
             identifier, "--no-color"],
            cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(lambda: output.poll() is None and output.kill())
        wait_until(lambda: (directory / "output.sock").exists(), output, "the output socket", seconds=60)
        log = self.home / "qwen-rollback.log"
        with open(log, "wb") as handle:
            backend = subprocess.Popen(
                [str(self.backend(engine)), "--session-id", identifier],
                cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
            self.addCleanup(lambda: backend.poll() is None and backend.kill())
            text = lambda: log.read_text(errors="replace")  # noqa: E731
            wait_until(lambda: "Active. Listening" in text(), backend,
                       "the backend to be ready", detail=text)
            prime = "My name is Ada."
            if KIVI:
                prime += " Remember my name." * 40
            self.tool(engine, "input_frontend", "--session-id", identifier,
                      "--prompt", prime)
            wait_until(lambda: text().count("Generation complete") == 1,
                       backend, "the priming reply", detail=text)
            target = struct.unpack_from("<Q", (directory / "context.meta").read_bytes(), END_OFFSET)[0]
            question = "Repeat my name."
            if KIVI:
                self.assertGreater(target, 128)
                self.assertNotEqual(target % 128, 0)
                question = "Use only the name from my first message. " * 20 + question
            self.tool(engine, "input_frontend", "--session-id", identifier,
                      "--rollback-checkpoint", "--prompt", question)
            wait_until(lambda: text().count("Generation complete") == 2,
                       backend, "the rejected reply", detail=text)
            first = self.history(directory)[target:]
            if KIVI:
                self.assertGreater(len(first), 128)

            self.tool(engine, "shutdown", "--session-id", identifier,
                      "--rollback-to", str(target))
            current = struct.unpack_from("<Q", (directory / "context.meta").read_bytes(), END_OFFSET)[0]
            self.assertEqual(current, target)
            self.assertIsNone(backend.poll(), "rollback restarted the backend")

            self.tool(engine, "input_frontend", "--session-id", identifier,
                      "--rollback-checkpoint", "--prompt", question)
            wait_until(lambda: text().count("Generation complete") == 3,
                       backend, "the corrected reply", detail=text)
            second = self.history(directory)[target:]
            self.assertEqual(second, first)
            self.assertIn("Rolled back the rejected turn", text())
            self.tool(engine, "shutdown", "--session-id", identifier)
            self.assertEqual(backend.wait(timeout=120), 0, text())

    @unittest.skipUnless(KIVI, "Qwen KIVI profile only")
    def test_kivi_cold_cow_fork_and_corrupt_cache_replay(self):
        engine = ENGINE
        if not self.backend(engine).exists() or not self.weights(engine).exists():
            self.skipTest("needs Qwen KIVI binaries and Q4_K_M weights")
        parent = self.tool(engine, "session_create").stdout.strip()
        child = self.tool(engine, "session_create").stdout.strip()
        root = self.home / ".moirae" / "session"
        source, target = root / parent, root / child
        self.turn(engine, parent, source, "My code word is cobalt. " + "Remember the code word. " * 30,
                  1, False, self.home / "fork-prime.log")
        original = (source / "attention.kv").read_bytes()
        clone = ctypes.CDLL(None, use_errno=True).clonefile
        clone.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32)
        clone.restype = ctypes.c_int
        for name in ("history.tokens", "context.meta", "attention.kv", "mamba.state"):
            (target / name).unlink(missing_ok=True)
            self.assertEqual(clone(os.fsencode(source / name), os.fsencode(target / name), 0), 0,
                             os.strerror(ctypes.get_errno()))
        with (target / "context.meta").open("r+b") as metadata:
            metadata.seek(16)
            metadata.write(struct.pack("<Q", int(child, 16)))
        query = "What is my code word?"
        child_log = self.home / "fork-child.log"
        self.turn(engine, child, target, query, 1, False, child_log)
        self.assertIn("Resumed from a saved state", child_log.read_text())
        self.assertEqual((source / "attention.kv").read_bytes(), original)
        self.turn(engine, parent, source, query, 1, False, self.home / "fork-parent.log")
        self.assertEqual(self.history(target), self.history(source))
        with (target / "attention.kv").open("r+b") as cache:
            cache.seek(32)
            byte = cache.read(1)
            cache.seek(32)
            cache.write(bytes([byte[0] ^ 1]))
        corrupt_log = self.home / "fork-corrupt.log"
        self.turn(engine, child, target, "Repeat it.", 1, False, corrupt_log)
        self.assertNotIn("Resumed from a saved state", corrupt_log.read_text())
        self.assertIn("the history is read again", corrupt_log.read_text())


if __name__ == "__main__":
    unittest.main()
