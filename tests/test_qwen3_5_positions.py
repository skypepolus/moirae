"""The positions of the Qwen3.5 engine's cursor against the NumPy reference (which matches Hugging Face's get_rope_index)."""
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "ananke" / "tools" / "qwen35_export"))
sys.path.insert(0, str(ROOT.parent / "ananke" / "tools" / "qwen_export"))
BINARY = ROOT / "build/test_qwen3_5_positions"

try:
    import reference
except ImportError as error:
    raise unittest.SkipTest(f"the reference needs the Hugging Face stack: {error}")


def positions(kinds, merged_grids, chunk=None):
    command = [str(BINARY), ",".join(map(str, kinds)), ",".join("%dx%d" % grid for grid in merged_grids)]
    if chunk:
        command.append(str(chunk))
    run = subprocess.run(command, capture_output=True, text=True, timeout=60)
    if run.returncode:
        raise AssertionError(run.stderr)
    return np.array([[int(v) for v in line.split()] for line in run.stdout.splitlines()]).reshape(-1, 3)


@unittest.skipUnless(BINARY.exists(), "run `make test_qwen3_5_positions` to build the test binary")
class PositionTests(unittest.TestCase):
    def check(self, kinds, merged_grids, chunk=None):
        # The reference takes patch grids (t, h, w); the engine's merged ones are a quarter of the area.
        expected = reference.mrope_positions(kinds, [(1, 2 * r, 2 * c) for r, c in merged_grids])
        np.testing.assert_array_equal(positions(kinds, merged_grids, chunk), expected)

    def test_text_images_and_the_text_between_them(self):
        self.check([0, 0, 1, 1, 1, 1, 0, 1, 1, 0, 0], [(2, 2), (1, 2)])
        self.check([1, 1, 1], [(1, 3)])
        self.check([0, 0, 0], [])
        self.check([0] + [1] * 6 + [0], [(3, 2)])
        self.check([1, 1, 1, 1, 0, 1, 1, 1, 1], [(2, 2), (2, 2)])

    def test_the_walk_may_stop_anywhere_in_an_image(self):
        kinds, grids = [0, 0] + [1] * 6 + [0, 0] + [1] * 4 + [0], [(2, 3), (2, 2)]
        for chunk in (1, 2, 3, 5, 7):
            with self.subTest(chunk=chunk):
                self.check(kinds, grids, chunk)

    def test_runs_that_do_not_match_the_grids_are_refused(self):
        with self.assertRaises(AssertionError):
            positions([0, 1, 1, 1], [(2, 2)])
        with self.assertRaises(AssertionError):
            positions([0, 1, 1, 1, 1], [(2, 2), (1, 1)])


if __name__ == "__main__":
    unittest.main()
