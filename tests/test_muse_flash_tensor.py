"""muse_attention_flash_tensor, the prompt attention on the Metal 4 tensor products, against a reference.

The kernel takes the bindings of muse_attention_flash_128: a cache that is flat or a ring of `window` slots,
and the chunk's own rows. Its products add their terms in another order than the SIMD-group matrices of
that kernel, so the two are compared with a double-precision reference and not bit for bit. What is exact:
one product for a tile against four steps, and a prompt cut into chunks anywhere.
"""
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("numpy is required")

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ROOT / "engines/muse-glimmer/kernels"
HEADS, KV_HEADS, HEAD_DIM, WINDOW = 32, 2, 128, 2048
QUERIES, THREADS = 32, 128   # MUSE_FLASH_TENSOR_QUERIES and 32 * MUSE_FLASH_TENSOR_SIMDS


def reference(q, keys, values, gate, first, window, rows):
    """Attention of `rows` of the chunk in float64. keys and values hold every position, in order."""
    out = np.zeros((len(rows), HEADS, HEAD_DIM))
    keys, values = keys.astype(np.float64), values.astype(np.float64)
    for n, token in enumerate(rows):
        position = first + token
        lowest = max(0, position + 1 - window) if window else 0
        for kv in range(KV_HEADS):
            heads = slice(kv * (HEADS // KV_HEADS), (kv + 1) * (HEADS // KV_HEADS))
            with np.errstate(all="ignore"):   # Accelerate raises spurious flags in matmul
                scores = q[token, heads].astype(np.float64) @ keys[lowest:position + 1, kv].T / np.sqrt(HEAD_DIM)
            weights = np.exp(scores - scores.max(axis=1, keepdims=True))
            weights /= weights.sum(axis=1, keepdims=True)
            with np.errstate(all="ignore"):
                out[n, heads] = weights @ values[lowest:position + 1, kv]
    return out / (1.0 + np.exp(-gate[rows].astype(np.float64)))


def cache(plane, first, window):
    """The positions before `first` as a kernel finds them: in order, or the latest in a ring."""
    if not window:
        return plane[:first] if first else np.zeros((1, KV_HEADS, HEAD_DIM), np.float16)
    ring = np.zeros((window, KV_HEADS, HEAD_DIM), np.float16)
    for position in range(max(0, first - window), first):
        ring[position % window] = plane[position]
    return ring


def random_case(seed, tokens, first):
    """Scores with a standard deviation near 4, as Muse's normalized queries and keys give."""
    rng = np.random.default_rng(seed)
    total = first + tokens
    q = (rng.standard_normal((tokens, HEADS, HEAD_DIM), dtype=np.float32) * 3.87).astype(np.float16)
    keys = rng.standard_normal((total, KV_HEADS, HEAD_DIM), dtype=np.float32).astype(np.float16)
    values = rng.standard_normal((total, KV_HEADS, HEAD_DIM), dtype=np.float32).astype(np.float16)
    gate = rng.standard_normal((tokens, HEADS, HEAD_DIM), dtype=np.float32).astype(np.float16)
    return q, keys, values, gate


class FlashTensorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)

        def library(name, source, *flags):
            subprocess.run(["xcrun", "-sdk", "macosx", "metal", "-O3", "-I" + str(ROOT / "include"), "-DMUSE_30B",
                            *flags, "-c", str(KERNELS / source), "-o", str(root / (name + ".air"))],
                           check=True, capture_output=True)
            subprocess.run(["xcrun", "-sdk", "macosx", "metallib", str(root / (name + ".air")),
                            "-o", str(root / (name + ".metallib"))], check=True, capture_output=True)

        try:
            library("tensor", "muse_flash_tensor.metal", "-std=metal4.0")
            library("stepwise", "muse_flash_tensor.metal", "-std=metal4.0", "-DMUSE_FLASH_TENSOR_STEPWISE")
            library("simd", "muse_glimmer.metal", "-DGRANITE_8B", "-I" + str(ROOT / "engines/granite-4.2/kernels"))
            subprocess.run(["xcrun", "--sdk", "macosx", "clang", "-fobjc-arc", "-O2", str(ROOT / "tests/metal_run.m"),
                            "-framework", "Metal", "-framework", "Foundation", "-o", str(root / "metal_run")],
                           check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError) as error:
            raise unittest.SkipTest("the Metal 4 toolchain is not available: %s" % error)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def attend(self, library, q, keys, values, gate, first, window):
        """One dispatch over the chunk q, with the positions before `first` in the cache."""
        root = Path(self.directory.name)
        tokens = len(q)
        planes = {1: q, 2: cache(keys, first, window), 3: cache(values, first, window), 4: gate,
                  5: keys[first:], 6: values[first:]}
        kernel, block, threads = (("muse_attention_flash_128", 32, 128) if library == "simd" else
                                  ("muse_attention_flash_tensor", QUERIES, THREADS))
        command = [str(root / "metal_run"), str(root / (library + ".metallib")), kernel,
                   "--grid", f"{(tokens + block - 1) // block},{HEADS},1", "--threads", f"{threads},1,1",
                   "--buf", f"0:-:{q.size * 2}"]
        for index, plane in planes.items():
            (root / f"in{index}.bin").write_bytes(np.ascontiguousarray(plane).tobytes())
            command += ["--buf", f"{index}:{root / f'in{index}.bin'}"]
        command += ["--const", "7:" + struct.pack("<6I", HEADS, KV_HEADS, HEAD_DIM, first, tokens, window).hex(),
                    "--dump", f"0:{root / 'out.bin'}"]
        run = subprocess.run(command, capture_output=True, text=True, timeout=300)
        self.assertEqual(run.returncode, 0, run.stderr)
        return np.frombuffer((root / "out.bin").read_bytes(), np.float16)[:q.size].reshape(q.shape)

    def test_as_close_to_the_reference_as_the_simd_kernel(self):
        cases = (
            (70, 0, 0),             # blocks of queries among their own keys, the last one short
            (33, 37, 0),            # a cache that ends inside a tile
            (1, 16, 0),
            (200, 4096, 0),         # tiles that every query of a block sees
            (40, 100, WINDOW),      # a ring that is not full yet
            (130, 3000, WINDOW),    # a ring that wraps, and a window that begins inside a tile
            (257, 4032, WINDOW),    # a chunk that ends a tile of the ring
            (2300, 100, WINDOW),    # a chunk longer than the window
            (150, 260, 96),         # a window that no tile divides
            (50, 7, 48),
        )
        for seed, (tokens, first, window) in enumerate(cases):
            with self.subTest(tokens=tokens, first=first, window=window):
                q, keys, values, gate = random_case(seed, tokens, first)
                rows = np.arange(tokens) if tokens <= 300 else np.r_[0:70, 1000:1070, tokens - 70:tokens]
                expected = reference(q, keys, values, gate, first, window, rows)
                tensor = self.attend("tensor", q, keys, values, gate, first, window)
                simd = self.attend("simd", q, keys, values, gate, first, window)
                np.testing.assert_allclose(tensor[rows], expected, rtol=3e-3, atol=3e-3)
                # About a unit in the last place of a half apart where they differ, on values of order 1.
                self.assertLess(float(np.abs(tensor.astype(np.float32) - simd.astype(np.float32)).max()), 2e-3)
                errors = [np.sqrt(np.mean((out[rows].astype(np.float64) - expected) ** 2)) for out in (tensor, simd)]
                self.assertLessEqual(errors[0], errors[1] * 1.01)
                self.assertLess(errors[0], 1e-4)

    def test_one_product_for_a_tile_is_four_steps_to_the_bit(self):
        # A long history, where most tiles leave every maximum as it was and take the single product.
        for tokens, first, window in ((96, 6000, 0), (96, 6000, WINDOW)):
            with self.subTest(window=window):
                q, keys, values, gate = random_case(100 + window, tokens, first)
                whole = self.attend("tensor", q, keys, values, gate, first, window)
                steps = self.attend("stepwise", q, keys, values, gate, first, window)
                np.testing.assert_array_equal(whole.view(np.uint16), steps.view(np.uint16))

    def test_a_prompt_gives_the_same_bits_however_it_is_cut(self):
        # Steps of 16 keys start at multiples of 16 positions whatever the chunks, and a step that a chunk
        # boundary or a ring cuts is gathered, so a cut anywhere leaves every output as it was.
        tokens = 320
        for first, window in ((0, 0), (4096, 0), (4096, WINDOW), (100, 0), (100, WINDOW), (777, 96), (5, 50)):
            q, keys, values, gate = random_case(200 + first + window, tokens, first)
            whole = self.attend("tensor", q, keys, values, gate, first, window)
            for cuts in ((64,), (160,), (48,), (50,), (7,), (1,), (319,), (33, 40, 171)):
                with self.subTest(first=first, window=window, cuts=cuts):
                    pieces, start = [], 0
                    for stop in (*cuts, tokens):
                        pieces.append(self.attend("tensor", q[start:stop], keys[:first + stop],
                                                  values[:first + stop], gate[start:stop], first + start, window))
                        start = stop
                    np.testing.assert_array_equal(np.concatenate(pieces).view(np.uint16), whole.view(np.uint16))

    def test_every_thread_owns_runs_of_four_elements_of_a_query(self):
        # What the engine checks before it uses the kernel.
        root = Path(self.directory.name)
        owned = QUERIES * HEAD_DIM // THREADS
        run = subprocess.run([str(root / "metal_run"), str(root / "tensor.metallib"),
                              "muse_attention_flash_tensor_layout", "--grid", "1,1,1", "--threads", f"{THREADS},1,1",
                              "--buf", f"0:-:{THREADS * owned * 4}", "--dump", f"0:{root / 'layout.bin'}"],
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr)
        layout = np.frombuffer((root / "layout.bin").read_bytes(), np.uint32)[:THREADS * owned]
        query, channel = layout >> 16, layout & 0xffff
        self.assertEqual(len(set(layout.tolist())), QUERIES * HEAD_DIM)
        self.assertTrue((query < QUERIES).all() and (channel < HEAD_DIM).all())
        runs = query.reshape(-1, 4)
        np.testing.assert_array_equal(runs, runs[:, :1] + np.zeros(4, np.uint32))


if __name__ == "__main__":
    unittest.main()
