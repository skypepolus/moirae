"""Muse Glimmer resumes its mixed global/ring KV cache from a verified checkpoint."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build/muse-glimmer-1.5-30b/q4_k"
MODELS = (
    Path(os.environ.get("MOIRAE_PATH") or Path.home() / ".moirae")
    / "bin"
)
WEIGHTS = (
    MODELS / "muse-glimmer-1.5-30b/q4_k"
    / "muse_glimmer_weights_aot.bin"
)
QUESTIONS = (
    "My name is Ada.",
    "My favorite color is green.",
    "What is my name and favorite color?",
)
END_OFFSET = 32


def history(directory):
    metadata = (directory / "context.meta").read_bytes()
    end = struct.unpack_from("<Q", metadata, END_OFFSET)[0]
    return list(struct.unpack(
        "<%dI" % end,
        (directory / "history.tokens").read_bytes()[:end * 4]))


class MuseCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not WEIGHTS.exists():
            raise unittest.SkipTest("Muse Q4_K weights are not installed")
        cls.home = Path(tempfile.mkdtemp(prefix="mc-", dir="/tmp"))
        root = cls.home / ".moirae"
        root.mkdir()
        for name in ("bin", "models", "weights"):
            source = MODELS.parent / name
            if source.exists():
                (root / name).symlink_to(source)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.home, ignore_errors=True)

    def environment(self, checkpoint):
        return dict(
            os.environ,
            HOME=str(self.home),
            MOIRAE_PATH=str(self.home / ".moirae"),
            MOIRAE_MUSE_WEIGHTS=str(WEIGHTS),
            MOIRAE_MUSE_CHECKPOINT="1" if checkpoint else "0",
            MOIRAE_HISTORY_CHECKPOINT_TOKENS="32",
            MOIRAE_MUSE_MAX_GEN_TOKENS="8",
        )

    def tool(self, name, *args, checkpoint):
        run = subprocess.run(
            [str(BUILD / ("muse_" + name)), *args],
            cwd=ROOT, env=self.environment(checkpoint),
            capture_output=True, text=True, timeout=120)
        self.assertEqual(
            run.returncode, 0,
            "%s failed:\n%s%s" % (name, run.stdout, run.stderr))
        return run

    @staticmethod
    def wait(predicate, process, log, description, seconds=600):
        deadline = time.monotonic() + seconds
        while not predicate():
            if process.poll() is not None and not predicate():
                raise AssertionError(
                    "%s exited before %s\n%s" %
                    (Path(process.args[0]).name, description,
                     Path(log).read_text(errors="replace")))
            if time.monotonic() > deadline:
                raise AssertionError("timed out waiting for " + description)
            time.sleep(0.05)

    def start(self, identifier, checkpoint, log_name, output_once=False):
        directory = self.home / ".moirae/session" / identifier
        env = self.environment(checkpoint)
        output = subprocess.Popen(
            [str(BUILD / "muse_output_frontend"),
             "--session-id", identifier, "--no-color",
             "--once" if output_once else "--stream"],
            cwd=ROOT, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL)
        self.addCleanup(lambda: output.poll() is None and output.kill())
        self.wait(
            lambda: (directory / "output.sock").exists(),
            output, "/dev/null", "output frontend")
        log = self.home / log_name
        handle = log.open("wb")
        backend = subprocess.Popen(
            [str(BUILD / "muse_glimmer_backend"),
             "--session-id", identifier],
            cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
        handle.close()
        self.addCleanup(lambda: backend.poll() is None and backend.kill())
        self.wait(
            lambda: "[Backend] Active on " in
            log.read_text(errors="replace"),
            backend, log, "backend readiness")
        return directory, output, backend, log

    def turn(self, identifier, question, checkpoint=True,
             crash=False, log_name="turn.log", output_once=False):
        directory, output, backend, log = self.start(
            identifier, checkpoint, log_name, output_once)
        before = len(log.read_text(errors="replace").split(
            "Generation complete:"))
        self.tool(
            "input_frontend", "--session-id", identifier,
            "--prompt", question, checkpoint=checkpoint)
        self.wait(
            lambda: len(log.read_text(errors="replace").split(
                "Generation complete:")) > before,
            backend, log, "generation")
        if crash:
            backend.kill()
            backend.wait(timeout=60)
            output.terminate()
            wire = output.communicate(timeout=60)[0]
            for name in ("backend.sock", "output.sock"):
                (directory / name).unlink(missing_ok=True)
        else:
            self.tool(
                "shutdown", "--session-id", identifier,
                checkpoint=checkpoint)
            self.assertEqual(backend.wait(timeout=600), 0)
            wire = output.communicate(timeout=60)[0]
        return directory, log.read_text(errors="replace"), wire

    def uninterrupted(self, checkpoint=False):
        identifier = self.tool(
            "session_create", checkpoint=checkpoint).stdout.strip()
        directory, output, backend, log = self.start(
            identifier, checkpoint, "uninterrupted.log")
        completed = 0
        for question in QUESTIONS:
            self.tool(
                "input_frontend", "--session-id", identifier,
                "--prompt", question, checkpoint=checkpoint)
            completed += 1
            self.wait(
                lambda: log.read_text(errors="replace").count(
                    "Generation complete:") >= completed,
                backend, log, "generation")
        self.tool(
            "shutdown", "--session-id", identifier,
            checkpoint=checkpoint)
        self.assertEqual(backend.wait(timeout=600), 0)
        output.communicate(timeout=60)
        return history(directory)

    def test_checkpoint_resume_and_invalid_fallback_match_one_backend(self):
        expected = self.uninterrupted()
        identifier = self.tool(
            "session_create", checkpoint=True).stdout.strip()

        directory, first_log, _ = self.turn(
            identifier, QUESTIONS[0], log_name="resume-1.log")
        self.assertTrue((directory / "attention.kv").exists())
        marker = directory / "mamba.state"
        with marker.open("rb") as stream:
            header = stream.read(80)
        self.assertEqual(header[:8], b"MAMBAST1")
        covers = struct.unpack_from("<Q", header, 24)[0]
        ring_bytes = struct.unpack_from("<Q", header, 32)[0]
        self.assertGreater(covers, 0)
        self.assertGreater(ring_bytes, 0)
        self.assertNotIn("Resumed Muse K/V checkpoint", first_log)

        with (directory / "attention.kv").open("r+b") as cache:
            cache.write(b"\x00\x7c")  # poison a live sliding-ring key

        _, second_log, _ = self.turn(
            identifier, QUESTIONS[1], crash=True,
            log_name="resume-2.log")
        self.assertIn(
            "Resumed Muse K/V checkpoint", second_log, second_log)
        with marker.open("r+b") as stream:
            stream.seek(48)
            byte = stream.read(1)
            stream.seek(48)
            stream.write(bytes([byte[0] ^ 1]))

        directory, fallback_log, fallback_wire = self.turn(
            identifier, QUESTIONS[2],
            log_name="resume-3.log")
        self.assertIn(
            "does not belong to this history", fallback_log,
            fallback_log)
        self.assertIn(b"\x0e", fallback_wire)
        self.assertEqual(history(directory), expected)

    def test_in_process_checkpoint_rolls_back_one_rejected_turn(self):
        identifier = self.tool(
            "session_create", checkpoint=True).stdout.strip()
        directory, output, backend, log = self.start(
            identifier, True, "rollback.log")
        self.tool(
            "input_frontend", "--session-id", identifier,
            "--prompt", QUESTIONS[0], checkpoint=True)
        self.wait(
            lambda: log.read_text(errors="replace").count(
                "Generation complete:") == 1,
            backend, log, "the priming reply")
        target = struct.unpack_from(
            "<Q", (directory / "context.meta").read_bytes(),
            END_OFFSET)[0]

        self.tool(
            "input_frontend", "--session-id", identifier,
            "--rollback-checkpoint", "--prompt", QUESTIONS[1],
            checkpoint=True)
        self.wait(
            lambda: log.read_text(errors="replace").count(
                "Generation complete:") == 2,
            backend, log, "the rejected reply")
        rejected = history(directory)[target:]

        self.tool(
            "shutdown", "--session-id", identifier,
            "--rollback-to", str(target), checkpoint=True)
        current = struct.unpack_from(
            "<Q", (directory / "context.meta").read_bytes(),
            END_OFFSET)[0]
        self.assertEqual(current, target)
        self.assertIsNone(
            backend.poll(), "rollback restarted the backend")
        with (directory / "mamba.state").open("rb") as stream:
            self.assertEqual(
                struct.unpack_from("<Q", stream.read(32), 24)[0],
                target)

        self.tool(
            "input_frontend", "--session-id", identifier,
            "--rollback-checkpoint", "--prompt", QUESTIONS[1],
            checkpoint=True)
        self.wait(
            lambda: log.read_text(errors="replace").count(
                "Generation complete:") == 3,
            backend, log, "the corrected reply")
        self.assertEqual(history(directory)[target:], rejected)
        self.assertIn(
            "Rolled back the rejected turn",
            log.read_text(errors="replace"))
        self.tool(
            "shutdown", "--session-id", identifier,
            checkpoint=True)
        self.assertEqual(backend.wait(timeout=600), 0)
        output.communicate(timeout=60)


if __name__ == "__main__":
    unittest.main()
