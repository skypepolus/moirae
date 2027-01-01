"""Muse Glimmer resumes its mixed global/ring KV cache from a verified checkpoint."""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
KIVI = os.environ.get("MUSE_KIVI8_G128") == "1"
W4A8 = os.environ.get("MUSE_W4A8") == "1"   # the ordinary cache and checkpoint, other activations
PROFILE = "muse-glimmer-1.5-30b" + ("-kivi8-g128" if KIVI else "-w4a8" if W4A8 else "")
BUILD = ROOT / "build" / PROFILE / "q4_k"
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
            MOIRAE_KV_CACHE_LIMIT_BYTES="0",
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

        cache_path = directory / "attention.kv"
        if KIVI:
            # A crash during an append must not invalidate the preceding marker.
            with cache_path.open("ab") as cache:
                cache.write(b"unfinished group")
        else:
            with cache_path.open("r+b") as cache:
                cache.write(b"\x00\x7c")  # poison a live sliding-ring key

        _, second_log, _ = self.turn(
            identifier, QUESTIONS[1], crash=True,
            log_name="resume-2.log")
        self.assertIn(
            "Resumed Muse K/V checkpoint", second_log, second_log)
        resumed = history(directory)
        self.assertEqual(resumed, expected[:len(resumed)])
        with (cache_path if KIVI else marker).open("r+b") as stream:
            stream.seek(8 if KIVI else 48)
            byte = stream.read(1)
            stream.seek(-1, os.SEEK_CUR)
            stream.write(bytes([byte[0] ^ 1]))

        directory, fallback_log, fallback_wire = self.turn(
            identifier, QUESTIONS[2],
            log_name="resume-3.log")
        self.assertIn(
            "does not belong to this history", fallback_log,
            fallback_log)
        self.assertIn(b"\x0e", fallback_wire)
        if W4A8:
            # The replay takes the earlier replies as a prompt, where they were decoded a token at a
            # time. Those kernels differ in the last place, which INT8 rounding can turn into a code
            # step, so the new reply may part from the uninterrupted one at a close call.
            replayed = int(re.search(r"Prefill complete: (\d+) tokens", fallback_log)[1])
            self.assertGreater(replayed, len(resumed))
            self.assertEqual(history(directory)[:replayed], expected[:replayed])
            self.assertGreater(len(history(directory)), replayed)
        else:
            self.assertEqual(history(directory), expected)

    def test_in_process_checkpoint_rolls_back_one_rejected_turn(self):
        identifier = self.tool(
            "session_create", checkpoint=True).stdout.strip()
        directory, output, backend, log = self.start(
            identifier, True, "rollback.log")
        self.tool(
            "input_frontend", "--session-id", identifier,
            "--prompt", ("The next stop is Paris. " * 360 if KIVI else "") + QUESTIONS[0],
            checkpoint=True)
        self.wait(
            lambda: log.read_text(errors="replace").count(
                "Generation complete:") == 1,
            backend, log, "the priming reply")
        target = struct.unpack_from(
            "<Q", (directory / "context.meta").read_bytes(),
            END_OFFSET)[0]
        with (directory / "mamba.state").open("rb") as stream:
            original = stream.read(80)
        if KIVI:
            packed = (directory / "attention.kv").read_bytes()

        self.tool(
            "input_frontend", "--session-id", identifier,
            "--rollback-checkpoint", "--prompt", QUESTIONS[1],
            checkpoint=True)
        self.wait(
            lambda: log.read_text(errors="replace").count(
                "Generation complete:") == 2,
            backend, log, "the rejected reply")
        rejected = history(directory)[target:]
        with (directory / "mamba.state").open("rb") as stream:
            rejected_header = stream.read(80)
        if KIVI:
            self.assertGreater((directory / "attention.kv").stat().st_size, len(packed))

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
            restored = stream.read(80)
            self.assertEqual(struct.unpack_from("<Q", restored, 24)[0], target)
            self.assertEqual(restored, original, "the restored ring fingerprint changed")
        if KIVI:
            self.assertEqual((directory / "attention.kv").read_bytes(), packed)

        self.tool(
            "input_frontend", "--session-id", identifier,
            "--rollback-checkpoint", "--prompt", QUESTIONS[1],
            checkpoint=True)
        self.wait(
            lambda: log.read_text(errors="replace").count(
                "Generation complete:") == 3,
            backend, log, "the corrected reply")
        self.assertEqual(history(directory)[target:], rejected)
        with (directory / "mamba.state").open("rb") as stream:
            self.assertEqual(stream.read(80), rejected_header)
        self.assertIn(
            "Rolled back the rejected turn",
            log.read_text(errors="replace"))
        self.tool(
            "shutdown", "--session-id", identifier,
            checkpoint=True)
        self.assertEqual(backend.wait(timeout=600), 0)
        output.communicate(timeout=60)

    @unittest.skipUnless(KIVI, "run make MUSE_KIVI8_G128=1 test_muse_checkpoint")
    def test_packed_fork_restores_tails_and_resumes_without_replay(self):
        from tests.benchmark_granite_kivi import clone_session

        sid = self.tool("session_create", checkpoint=True).stdout.strip()
        source, log, initial = self.turn(sid, "Depot 17 has green doors. " * 350 + QUESTIONS[0])
        self.assertIn("Muse KIVI-8 G128", log)
        # A gateway can rebuild the conversation as one prompt in a fresh session.
        prefix, _, reply = initial.partition(b"\x02")
        total = int(re.search(r"Prefill complete: (\d+) tokens", log)[1])
        updates = [(int(a), int(b)) for a, b in re.findall(rb"\x0f(\d+)/(\d+)\x1a", prefix)]
        self.assertTrue(updates)
        self.assertTrue(any(0 < current < total for current, _ in updates))
        self.assertEqual(updates[-1], (total, total))
        self.assertEqual({n for _, n in updates}, {total})
        self.assertTrue(all(a[0] < b[0] for a, b in zip(updates, updates[1:])))
        self.assertNotIn(b"\x0f", reply)
        before = history(source)
        self.assertGreater(len(before), 2048)
        self.assertNotEqual(len(before) % 128, 0)
        expected_bytes = 8 + (2 * (len(before) // 128) - 1) * 13 * 2 * 16896
        cache = source / "attention.kv"
        self.assertEqual(cache.stat().st_size, expected_bytes)
        original = cache.read_bytes()
        clone = clone_session(source)
        shutil.copyfile(source / "mamba.state", clone / "mamba.state")
        resumed = "Resumed Muse K/V checkpoint at %d tokens" % len(before)
        _, child_log, wire = self.turn(clone.name, QUESTIONS[1])
        self.assertIn(resumed, child_log)
        self.assertNotIn(b"\x0e", wire)
        self.assertEqual(history(source), before)
        self.assertEqual(cache.read_bytes(), original)
        _, parent_log, _ = self.turn(sid, QUESTIONS[1])
        self.assertIn(resumed, parent_log)
        self.assertEqual(history(clone), history(source))
        self.assertEqual((clone / "attention.kv").read_bytes(), cache.read_bytes())
        with (clone / "mamba.state").open("rb") as child, (source / "mamba.state").open("rb") as parent:
            self.assertEqual(child.read(80), parent.read(80))


if __name__ == "__main__":
    unittest.main()
