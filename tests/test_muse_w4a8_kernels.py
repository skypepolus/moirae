"""The Muse W4A8 kernels against NumPy written from the definition of the arithmetic.

The input of a linear layer becomes INT8 codes with one scale a token; a prompt multiplies the codes by the
4-bit codes of Q4_K blocks in integers and folds each block's sums into FP32 with the block's two factors.
Every step is defined to the bit, so the comparisons are exact.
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
TOKEN_TILE, OUTPUT_TILE, THREADS, OWNED = 128, 32, 128, 32
NAN_BITS = 0x7e00


def u32(*values):
    return struct.pack("<%dI" % len(values), *values).hex()


def scales_of(x):
    """half(max(amax / 127, 2^-24)) a row, NaN where the row is not finite."""
    largest = (x.view(np.uint16) & 0x7fff).max(axis=1)
    amax = largest.view(np.float16).astype(np.float32)
    with np.errstate(invalid="ignore", over="ignore"):
        scale = np.maximum(amax * (np.float32(1) / np.float32(127)), np.float32(2.0 ** -24))
        scale = scale.astype(np.float16).astype(np.float32)
    scale[largest > 0x7bff] = np.nan
    return scale


def codes_of(x, scale):
    valid = ~np.isnan(scale)
    codes = np.zeros(x.shape, np.int32)
    codes[valid] = np.clip(np.rint(x[valid].astype(np.float32) / scale[valid, None]), -127, 127)
    return codes


def affine_blocks(rng, rows, blocks):
    """Q4_K blocks with unit sub-block scales and one minimum, as Muse's are, and their fields."""
    data = np.zeros((rows, blocks, 144), np.uint8)
    d = (np.abs(rng.normal(0.004, 0.002, (rows, blocks))) + 1e-4).astype(np.float16)
    dmin = np.abs(rng.normal(0.03, 0.01, (rows, blocks))).astype(np.float16)
    m = rng.integers(0, 64, (rows, blocks), dtype=np.uint8)
    q = rng.integers(0, 16, (rows, blocks, 256), dtype=np.uint8)
    data[:, :, 0:2] = d.view(np.uint8).reshape(rows, blocks, 2)
    data[:, :, 2:4] = dmin.view(np.uint8).reshape(rows, blocks, 2)
    for j in range(4):
        data[:, :, 4 + j] = 1
        data[:, :, 8 + j] = (m & 63) | ((m >> 4) << 6)
        data[:, :, 12 + j] = 1 | ((m & 15) << 4)
    chunks = q.reshape(rows, blocks, 4, 64)
    data[:, :, 16:] = (chunks[..., :32] | (chunks[..., 32:] << 4)).reshape(rows, blocks, 128)
    return data, d.astype(np.float32), dmin.astype(np.float32) * m.astype(np.float32), q.astype(np.int64)


def reference_product(codes, scale, d, offset, q):
    """half(scale * acc), acc folded a block at a time with two fused multiply-adds."""
    tokens, width = codes.shape
    rows, blocks = d.shape
    coded = np.einsum("tgk,rgk->gtr", codes.reshape(tokens, blocks, 256).astype(np.int64), q - 8)
    plain = codes.reshape(tokens, blocks, 256).sum(axis=2)
    e = np.float32(8) * d - offset
    acc = np.zeros((tokens, rows), np.float32)
    for g in range(blocks):
        # Products of these operands are exact in double precision, and so are the sums.
        first = (d[None, :, g].astype(np.float64) * coded[g] + acc).astype(np.float32)
        acc = (e[None, :, g].astype(np.float64) * plain[:, g, None] + first).astype(np.float32)
    with np.errstate(invalid="ignore", over="ignore"):
        return (scale[:, None] * acc).astype(np.float16)


class W4A8KernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        try:
            subprocess.run(["xcrun", "-sdk", "macosx", "metal", "-std=metal4.0", "-O3", "-I" + str(ROOT / "include"),
                            "-c", str(ROOT / "engines/muse-glimmer/kernels/muse_w4a8.metal"),
                            "-o", str(root / "k.air")], check=True, capture_output=True)
            subprocess.run(["xcrun", "-sdk", "macosx", "metallib", str(root / "k.air"),
                            "-o", str(root / "k.metallib")], check=True, capture_output=True)
            subprocess.run(["xcrun", "--sdk", "macosx", "clang", "-fobjc-arc", "-O2", str(ROOT / "tests/metal_run.m"),
                            "-framework", "Metal", "-framework", "Foundation", "-o", str(root / "metal_run")],
                           check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError) as error:
            raise unittest.SkipTest("the Metal 4 toolchain is not available: %s" % error)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def run_kernel(self, kernel, grid, threads, buffers, constants=(), dumps=()):
        """buffers: index -> bytes or a size to zero-fill; dumps: index -> (dtype, count)."""
        root = Path(self.directory.name)
        command = [str(root / "metal_run"), str(root / "k.metallib"), kernel,
                   "--grid", ",".join(map(str, grid)), "--threads", f"{threads},1,1"]
        for index, content in buffers.items():
            if isinstance(content, int):
                command += ["--buf", f"{index}:-:{content}"]
            else:
                data, size = content if isinstance(content, tuple) else (content, 0)
                (root / f"in{index}.bin").write_bytes(data.tobytes())
                command += ["--buf", f"{index}:{root / f'in{index}.bin'}:{size}"]
        for index, value in constants:
            command += ["--const", f"{index}:{value}"]
        for index in dumps:
            command += ["--dump", f"{index}:{root / f'out{index}.bin'}"]
        run = subprocess.run(command, capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr)
        return [np.frombuffer((root / f"out{index}.bin").read_bytes(), dtype)[:count]
                for index, (dtype, count) in dumps.items()]

    def quantize(self, x):
        tokens, width = x.shape
        blocks = width // 256
        codes, sums, scales = self.run_kernel(
            "muse_w4a8_quantize", (tokens, 1, 1), 1024,
            {0: tokens * width, 1: tokens * blocks * 2, 2: tokens * 4, 3: x}, [(4, u32(width))],
            {0: (np.int8, tokens * width), 1: (np.int16, tokens * blocks), 2: (np.float32, tokens)})
        return codes.reshape(tokens, width), sums.reshape(tokens, blocks), scales

    @staticmethod
    def activations(rng, tokens, width):
        """Rows over many magnitudes, with ties at .5, a zero row, a subnormal row and unusable rows."""
        x = (rng.normal(0, 1, (tokens, width)) * np.exp(rng.normal(0, 3, (tokens, 1)))).astype(np.float16)
        x[1] = 0
        x[2] = (rng.normal(0, 1, width) * 1e-7).astype(np.float16)
        x[3] = 1
        x[3, 0] = 127
        x[3, 1:101] = np.arange(100, dtype=np.float16) + np.float16(0.5)
        x[4] = rng.integers(-2000, 2001, width).astype(np.float16) * np.float16(0.125)
        x[5, 7] = np.inf
        x[6, width - 1] = np.nan
        x[6, 0] = np.inf
        return x

    def test_codes_sums_and_scales_of_a_prompt(self):
        rng = np.random.default_rng(1)
        for width in (256, 768, 8448):   # one block, a few, and more blocks than SIMD groups
            with self.subTest(width=width):
                x = self.activations(rng, 40, width)
                codes, sums, scales = self.quantize(x)
                expected_scale = scales_of(x)
                expected = codes_of(x, expected_scale)
                np.testing.assert_array_equal(scales.view(np.uint32), expected_scale.view(np.uint32))
                np.testing.assert_array_equal(codes, expected)
                np.testing.assert_array_equal(sums, expected.reshape(40, width // 256, 256).sum(axis=2))
                self.assertEqual(np.abs(expected[3]).max(), 127)
                self.assertTrue(np.isnan(expected_scale[5]) and np.isnan(expected_scale[6]))

    def test_division_is_exact_at_ties(self):
        # x = (n + 1/2) scale exactly: a reciprocal or a fused product would round some of these away.
        rng = np.random.default_rng(2)
        width = 2048
        scale = (np.abs(rng.normal(0, 1, (64, 1))) + 0.01).astype(np.float16)
        n = rng.integers(-126, 126, (64, width))
        x = ((n + 0.5) * scale.astype(np.float64)).astype(np.float16)
        x[:, 0] = (127 * scale.astype(np.float64)[:, 0]).astype(np.float16)
        expected_scale = scales_of(x)
        expected = codes_of(x, expected_scale)
        quotient = x.astype(np.float64) / expected_scale.astype(np.float64)[:, None]
        self.assertGreater(int((np.abs(quotient - np.floor(quotient) - 0.5) == 0).sum()), 1000)
        codes, _, _ = self.quantize(x)
        np.testing.assert_array_equal(codes, expected)

    def quantize_one(self, row):
        codes, scale = self.run_kernel("muse_w4a8_quantize_one", (1, 1, 1), 1024,
                                       {0: row.size * 2, 1: 4, 2: row}, [(3, u32(row.size))],
                                       {0: (np.float16, row.size), 1: (np.float32, 1)})
        return codes, scale

    def test_one_token_has_the_codes_of_a_prompt(self):
        rng = np.random.default_rng(3)
        for width in (256, 6656, 19968):
            x = self.activations(rng, 8, width)
            expected_scale = scales_of(x)
            expected = codes_of(x, expected_scale)
            for token in range(8):
                with self.subTest(width=width, token=token):
                    codes, scale = self.quantize_one(x[token])
                    np.testing.assert_array_equal(scale.view(np.uint32), expected_scale[token:token + 1].view(np.uint32))
                    np.testing.assert_array_equal(codes, expected[token].astype(np.float16))

    def repack(self, data, rows, blocks):
        chunks = rows * blocks * 4
        nibbles, table = self.run_kernel(
            "muse_w4a8_repack", ((chunks + 63) // 64, 1, 1), 64,
            {0: rows * blocks * 128, 1: rows * blocks * 8, 2: data}, [(3, u32(rows, blocks * 256))],
            {0: (np.uint8, rows * blocks * 128), 1: (np.float32, rows * blocks * 2)})
        return nibbles, table

    def test_repacked_codes_and_factors(self):
        rng = np.random.default_rng(4)
        rows, blocks = 37, 3   # a last threadgroup with idle threads
        data, d, offset, q = affine_blocks(rng, rows, blocks)
        nibbles, table = self.repack(data, rows, blocks)
        signed = (q.reshape(rows, blocks * 256) - 8) & 15
        np.testing.assert_array_equal(nibbles.reshape(rows, -1), signed[:, 0::2] | (signed[:, 1::2] << 4))
        table = table.reshape(blocks, 2, rows)
        np.testing.assert_array_equal(table[:, 0], d.T)
        np.testing.assert_array_equal(table[:, 1], (np.float32(8) * d - offset).T)

    def product(self, x, data, rows, blocks):
        tokens, width = x.shape
        padded = (tokens + TOKEN_TILE - 1) // TOKEN_TILE * TOKEN_TILE
        codes, sums, scales = self.quantize(x)
        nibbles, table = self.repack(data, rows, blocks)
        out, = self.run_kernel(
            "muse_w4a8_product", (padded // TOKEN_TILE, rows // OUTPUT_TILE, 1), THREADS,
            {0: tokens * rows * 2, 1: (codes, padded * width), 2: nibbles, 3: table,
             4: (sums, padded * blocks * 2), 5: (scales, padded * 4)},
            [(6, u32(tokens, rows, width))], {0: (np.float16, tokens * rows)})
        return out.reshape(tokens, rows), codes.astype(np.int32), scales

    def test_the_product_of_a_prompt(self):
        rng = np.random.default_rng(5)
        for tokens, rows, blocks in ((200, 64, 3), (7, 32, 1), (257, 96, 2)):
            with self.subTest(tokens=tokens, rows=rows, blocks=blocks):
                data, d, offset, q = affine_blocks(rng, rows, blocks)
                x = self.activations(rng, tokens, blocks * 256)
                out, codes, scales = self.product(x, data, rows, blocks)
                expected = reference_product(codes, scales, d, offset, q)
                np.testing.assert_array_equal(np.isnan(out), np.isnan(expected))
                usable = ~np.isnan(scales)
                np.testing.assert_array_equal(out[usable].view(np.uint16), expected[usable].view(np.uint16))
                self.assertTrue(np.isnan(out[5]).all() and np.isnan(out[6]).all())
                # Against the unquantized product, where it fits a half: only the rounding of the
                # activations is between them.
                finite = usable & np.isfinite(expected).all(axis=1)
                self.assertGreater(int(finite.sum()), tokens // 2)
                weights = (d[:, :, None] * q.reshape(rows, blocks, 256) - offset[:, :, None]).reshape(rows, -1)
                with np.errstate(all="ignore"):   # Accelerate raises spurious flags in matmul
                    full = x[finite].astype(np.float64) @ weights.astype(np.float64).T
                error = np.abs(out[finite].astype(np.float64) - full).sum() / np.abs(full).sum()
                self.assertLess(error, 0.03)

    def test_one_token_agrees_with_the_prompt(self):
        rng = np.random.default_rng(7)
        rows, blocks = 70, 5   # a last threadgroup of two rows; odd and even blocks
        width = blocks * 256
        data, d, offset, q = affine_blocks(rng, rows, blocks)
        x = self.activations(rng, 12, width)
        padded_rows = 96
        padded, _, _, _ = affine_blocks(rng, padded_rows, blocks)
        padded[:rows] = data
        prompt, codes, scales = self.product(x, padded, padded_rows, blocks)
        weights = (d[:, :, None].astype(np.float64) * q.reshape(rows, blocks, 256) - offset[:, :, None]).reshape(rows, -1)
        for token in (0, 1, 3, 4, 7, 11, 5):
            with self.subTest(token=token):
                one_codes, one_scale = self.quantize_one(x[token])
                out, = self.run_kernel("muse_w4a8_gemv", ((rows + 3) // 4, 1, 1), 128,
                                       {0: rows * 2, 1: one_codes, 2: one_scale, 3: data},
                                       [(4, u32(rows, width))], {0: (np.float16, rows)})
                if np.isnan(scales[token]):
                    self.assertTrue(np.isnan(out).all())
                    continue
                with np.errstate(all="ignore"):   # Accelerate raises spurious flags in matmul
                    exact = (float(scales[token]) * (weights @ codes[token].astype(np.float64))).astype(np.float16)
                finite = np.isfinite(exact)
                steps = np.abs(out[finite].view(np.int16).astype(np.int32) - exact[finite].view(np.int16))
                self.assertLessEqual(int(steps.max(initial=0)), 1)
                np.testing.assert_array_equal(np.isfinite(out), finite)
                # The prompt's product of the same row: FP32 sums in another order.
                same = out[finite].view(np.uint16) == prompt[token, :rows][finite].view(np.uint16)
                self.assertGreater(same.mean(), 0.98)
                self.assertLessEqual(int(np.abs(out[finite].view(np.int16).astype(np.int32)
                                                - prompt[token, :rows][finite].view(np.int16)).max(initial=0)), 1)

    def test_every_thread_owns_runs_of_four_rows_of_a_token(self):
        layout, = self.run_kernel("muse_w4a8_layout", (1, 1, 1), THREADS, {0: THREADS * OWNED * 4}, (),
                                  {0: (np.uint32, THREADS * OWNED)})
        rows, tokens = layout >> 16, layout & 0xffff
        self.assertEqual(len(set(layout.tolist())), TOKEN_TILE * OUTPUT_TILE)
        self.assertTrue((rows < OUTPUT_TILE).all() and (tokens < TOKEN_TILE).all())
        runs_rows, runs_tokens = rows.reshape(-1, 4), tokens.reshape(-1, 4)
        np.testing.assert_array_equal(runs_rows, runs_rows[:, :1] + np.arange(4))
        np.testing.assert_array_equal(runs_tokens, runs_tokens[:, :1] + np.zeros(4, np.uint32))

    def test_blocks_that_are_not_one_scale_and_one_minimum_are_counted(self):
        rng = np.random.default_rng(6)
        data, _, _, _ = affine_blocks(rng, 50, 4)
        flat = data.reshape(200, 144).copy()
        flat[3, 4] = 2            # a scale among the first four sub-blocks
        flat[17, 6] |= 0x40       # the upper bits of a scale among the last four
        flat[40, 15] ^= 0x03      # the low bits of such a scale
        flat[90, 9] ^= 0x01       # a minimum among the first four
        flat[151, 13] ^= 0x10     # the low bits of a minimum among the last four
        flat[199, 11] ^= 0x80     # its upper bits
        for blocks, expected in ((200, 6), (100, 4), (3, 0)):
            with self.subTest(blocks=blocks):
                count, = self.run_kernel("muse_w4a8_check", ((blocks + 255) // 256, 1, 1), 256,
                                         {0: 4, 1: flat}, [(2, u32(blocks))], {0: (np.uint32, 1)})
                self.assertEqual(int(count[0]), expected)


if __name__ == "__main__":
    unittest.main()
