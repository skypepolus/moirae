"""Real Granite Extended prefill checkpoints. Run with make test_granite_checkpoint."""
from pathlib import Path
import re
import unittest

if __package__:
    from . import benchmark_granite_kivi as bench
else:
    import benchmark_granite_kivi as bench


BUILD = Path(__file__).absolute().parents[1] / "build/granite-4.2"
KIVI = BUILD / "30b-512k-kivi8-g128"


@unittest.skipUnless(bench.WEIGHTS.is_file(), "the shared Granite 30B Q4_K_M weights are not installed")
@unittest.skipUnless((KIVI / "q4_k_m/granite_backend").is_file(), "build with make test_granite_checkpoint")
class GraniteCheckpointTests(unittest.TestCase):
    def test_first_token_and_rng_survive_a_new_process(self):
        weights = bench.weight_bytes()
        for build in (BUILD / "30b-512k", KIVI):
            with self.subTest(profile=build.name):
                # 1,452 + 96 crosses a key group boundary during decode.
                direct = bench.run(build, "short", 96, build == KIVI, weights)
                resumed = bench.run(build, "short", 96, build == KIVI, weights, suspend_seconds=0)
                self.assertEqual(resumed["replayed"], 0)
                self.assertEqual(resumed["reply_sha256"], direct["reply_sha256"])

    def test_stale_or_damaged_snapshot_cannot_append_a_reply(self):
        with bench.new_session(KIVI, 12) as (session, env):
            bench.engine(KIVI, session, env, True, bench.FILLER * 12 + bench.TASK, suspend=True)
            end = bench.history_end(session)
            cache = session / "attention.kv"
            for path, offset in ((session / "history.tokens", 0), (cache, -40)):
                with self.subTest(file=path.name), path.open("r+b") as stream:
                    index = offset if offset >= 0 else path.stat().st_size + offset
                    stream.seek(index)
                    original = stream.read(1)
                    stream.seek(index)
                    stream.write(bytes([original[0] ^ 1]))
                    stream.flush()
                    with self.assertRaisesRegex(RuntimeError, "invalid or incompatible Granite prefill checkpoint"):
                        bench.engine(KIVI, session, env, True)
                    self.assertEqual(bench.history_end(session), end)
                    stream.seek(index)
                    stream.write(original)

            log, _ = bench.engine(KIVI, session, env, True)
            self.assertIn("Pre-fill complete: 0 tokens", log)
            self.assertEqual(bench.history_end(session), end + 12)
            self.assertEqual(bench.checkpoint_magic(cache), b"GRNTUR02")
            with self.assertRaisesRegex(RuntimeError, "invalid or incompatible Granite prefill checkpoint"):
                bench.engine(KIVI, session, env, True)
            self.assertEqual(bench.history_end(session), end + 12)

    def test_completed_turn_snapshot_is_forkable_without_replay(self):
        for build, kivi in ((BUILD / "30b-512k", False), (KIVI, True)):
            with self.subTest(profile=build.name), bench.new_session(
                    build, 12) as (session, env):
                first, _ = bench.engine(
                    build, session, env, kivi,
                    bench.FILLER * 12 + bench.TASK)
                source_end = bench.history_end(session)
                checkpoint = session / "attention.kv"
                self.assertIn(
                    "Saved Granite completed-turn checkpoint", first)
                self.assertEqual(
                    bench.checkpoint_magic(checkpoint), b"GRNTUR02")
                before_meta = (session / "context.meta").read_bytes()
                before_checkpoint = checkpoint.read_bytes()

                clones = [bench.clone_session(session) for _ in range(2)]
                replies = []
                for clone in clones:
                    log, _ = bench.engine(
                        build, clone, env, kivi,
                        "Compare the two forked continuations.")
                    self.assertIn(
                        "Restored Granite completed-turn checkpoint", log)
                    prefill = re.search(
                        r"Pre-fill complete: \d+ tokens from offset (\d+)",
                        log)
                    self.assertIsNotNone(prefill)
                    self.assertEqual(int(prefill[1]), source_end)
                    replies.append(
                        (clone / "history.tokens").read_bytes()[-12 * 4:])
                self.assertEqual(replies[0], replies[1])

                damaged = bench.clone_session(session)
                with (damaged / "attention.kv").open("r+b") as stream:
                    stream.seek(-1, 2)
                    value = stream.read(1)[0]
                    stream.seek(-1, 2)
                    stream.write(bytes([value ^ 1]))
                log, _ = bench.engine(
                    build, damaged, env, kivi,
                    "Compare the two forked continuations.")
                self.assertIn("turn checkpoint is unusable", log)
                replayed = re.search(
                    r"Pre-fill complete: (\d+) tokens from offset 0", log)
                self.assertIsNotNone(replayed)
                self.assertEqual(int(replayed[1]), source_end + 23)
                self.assertEqual(
                    (session / "context.meta").read_bytes(), before_meta)
                self.assertEqual(
                    checkpoint.read_bytes(), before_checkpoint)


if __name__ == "__main__":
    unittest.main()
