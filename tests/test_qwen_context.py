"""The context limit a Qwen3.5/3.8 engine is built with, from the Mac's memory (tools/qwen_context.py)."""
import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("qwen_context", ROOT / "tools" / "qwen_context.py")
qwen_context = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(qwen_context)
GIB = 1024 ** 3
FP16 = qwen_context.WEIGHTS["fp16"]
Q4 = qwen_context.WEIGHTS["q4_k_m"]


class ContextForTests(unittest.TestCase):
    def test_the_limit_grows_with_the_memory_for_the_default_q4_k_m_weights(self):
        table = {8: 16384, 16: 16384, 20: 16384, 24: 32768, 32: 131072, 36: 131072, 48: 262144, 64: 262144,
                 128: 262144, 512: 262144}
        for gib, expected in table.items():
            with self.subTest(memory="%d GiB" % gib):
                self.assertEqual(qwen_context.context_for(gib * GIB, Q4), expected)

    def test_the_weights_of_a_heavier_precision_leave_less_room(self):
        self.assertEqual(qwen_context.context_for(64 * GIB, FP16), 16384, "FP16 does not fit 64 GiB at all: the smallest")
        self.assertEqual(qwen_context.context_for(72 * GIB, FP16), 32768)
        self.assertEqual(qwen_context.context_for(80 * GIB, FP16), 131072)
        self.assertEqual(qwen_context.context_for(96 * GIB, FP16), 262144)

    def test_what_fits_is_exact_at_the_edge(self):
        weights, other = Q4, qwen_context.OTHER_BYTES
        need = (weights + other + 131072 * qwen_context.KV_BYTES_PER_TOKEN) / qwen_context.MEMORY_SHARE
        self.assertEqual(qwen_context.context_for(int(need) + 1, weights), 131072)
        self.assertEqual(qwen_context.context_for(int(need) - 1, weights), 65536)

    def test_the_command_prints_the_number_the_makefile_uses(self):
        def ask(*arguments):
            run = subprocess.run([sys.executable, str(ROOT / "tools" / "qwen_context.py"), *arguments],
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            return run.stdout.strip()
        self.assertEqual(ask("--memory", str(32 * GIB)), "131072", "Q4_K_M by default")
        self.assertEqual(ask("--memory", str(64 * GIB), "--precision", "fp16"), "16384")
        self.assertEqual(ask("--memory", str(64 * GIB), "--precision", "q8_0"), "262144")
        self.assertEqual(ask("--memory", str(64 * GIB), "--weights", str(FP16)), "16384")


if __name__ == "__main__":
    unittest.main()
