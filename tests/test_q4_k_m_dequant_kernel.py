"""qwen_dequant_q4_k_m_f16 (the Q4_K_M prefill predecode) against the Q4_K and Q6_K block layouts of ggml.

The kernel turns a quantized [N][K] weight matrix into FP16 once, so that a batch of tokens can multiply by it
with the FP16 matrix kernel; its values must be those of the per-element decoder the weight-stationary kernel
uses. The reference here is NumPy code written from the block layouts.

qwen_gemv_q4_k_m (one token's product, the decode path) reads the same blocks a lane at a time, with its own
decoding of the packed 6-bit scales, and is checked against the same reference.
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
Q4_K, Q6_K = 12, 14


def random_blocks(rng, count, size, half_offsets):
    """Random block bytes whose half-precision scale fields hold small positive numbers."""
    blocks = rng.integers(0, 256, (count, size), dtype=np.uint8)
    for offset in half_offsets:
        blocks[:, offset:offset + 2] = np.frombuffer(
            rng.uniform(0.001, 0.05, count).astype(np.float16).tobytes(), np.uint8).reshape(count, 2)
    return blocks


def decode_q4_k(blocks):
    d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32)[:, 0]
    dmin = blocks[:, 2:4].copy().view(np.float16).astype(np.float32)[:, 0]
    scales, qs = blocks[:, 4:16].astype(np.int32), blocks[:, 16:144].astype(np.int32)
    out = np.zeros((len(blocks), 256), np.float32)
    for g in range(8):
        if g < 4:
            sc, mn = scales[:, g] & 63, scales[:, g + 4] & 63
        else:
            sc = (scales[:, g + 4] & 15) | ((scales[:, g - 4] >> 6) << 4)
            mn = (scales[:, g + 4] >> 4) | ((scales[:, g] >> 6) << 4)
        packed = qs[:, (g // 2) * 32:(g // 2) * 32 + 32]
        q = (packed >> 4) if g & 1 else (packed & 15)
        out[:, g * 32:(g + 1) * 32] = (d * sc)[:, None] * q - (dmin * mn)[:, None]
    return out


def decode_q6_k(blocks):
    ql, qh = blocks[:, 0:128].astype(np.int32), blocks[:, 128:192].astype(np.int32)
    scales = blocks[:, 192:208].copy().view(np.int8).astype(np.float32)
    d = blocks[:, 208:210].copy().view(np.float16).astype(np.float32)[:, 0]
    out = np.zeros((len(blocks), 256), np.float32)
    for n in range(2):
        low, high = ql[:, n * 64:n * 64 + 64], qh[:, n * 32:n * 32 + 32]
        for k in range(4):
            nibble = low[:, (k & 1) * 32:(k & 1) * 32 + 32]
            nibble = (nibble & 15) if k < 2 else (nibble >> 4)
            q = (nibble | (((high >> (2 * k)) & 3) << 4)) - 32
            for half_group in range(2):
                scale = scales[:, n * 8 + k * 2 + half_group]
                lanes = slice(half_group * 16, half_group * 16 + 16)
                start = n * 128 + k * 32
                out[:, start:start + 32][:, lanes] = (d * scale)[:, None] * q[:, lanes]
    return out


class DequantKernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        kernels = ROOT / "engines/granite-4.2/kernels"

        def compile_library(name, *models, metal4=False):
            command = ["xcrun", "-sdk", "macosx", "metal"]
            if metal4:
                command += ["-std=metal4.0", "-DQWEN_METAL_USE_TENSOR"]
            subprocess.run(command + ["-O3", "-I" + str(kernels),
                            "-I" + str(ROOT / "include"), *("-D" + model for model in models), "-c",
                            str(kernels / "q4_k_m/granite_gemm.metal"), "-o", str(root / "k.air")], check=True)
            subprocess.run(["xcrun", "-sdk", "macosx", "metallib", str(root / "k.air"),
                            "-o", str(root / (name + ".metallib"))], check=True)

        try:
            compile_library("k", "GRANITE_8B")
            subprocess.run(["xcrun", "--sdk", "macosx", "clang", "-fobjc-arc", "-O2", str(ROOT / "tests/metal_run.m"),
                            "-framework", "Metal", "-framework", "Foundation", "-o", str(root / "metal_run")],
                           check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError) as error:
            raise unittest.SkipTest("the Metal toolchain is not available: %s" % error)
        compile_library("kivi", "GRANITE_30B_KIVI8_G128")
        compile_library("qwen_kivi", "GRANITE_8B", "Q35_KIVI")
        compile_library("kivi_metal4", "GRANITE_30B_KIVI8_G128", metal4=True)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def dequantize(self, blocks, rows, k, weight_type):
        root = Path(self.directory.name)
        source, result = root / "w.bin", root / "out.bin"
        source.write_bytes(blocks.tobytes())
        groups = rows * (k // 32)
        run = subprocess.run(
            [str(root / "metal_run"), str(root / "k.metallib"), "qwen_dequant_q4_k_m_f16",
             "--grid", f"{(groups + 127) // 128},1,1", "--threads", "128,1,1",
             "--buf", f"0:-:{rows * k * 2}", "--buf", f"1:{source}",
             "--const", "2:" + struct.pack("<I", rows).hex(), "--const", "3:" + struct.pack("<I", k).hex(),
             "--const", "4:" + struct.pack("<I", weight_type).hex(), "--dump", f"0:{result}"],
            capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr)
        return np.frombuffer(result.read_bytes(), np.float16)[:rows * k].reshape(rows, k)

    def check(self, weight_type, size, offsets, decode, rows, k):
        rng = np.random.default_rng(weight_type)
        blocks = random_blocks(rng, rows * (k // 256), size, offsets)
        expected = decode(blocks).reshape(rows, k).astype(np.float16)
        np.testing.assert_array_equal(self.dequantize(blocks, rows, k, weight_type), expected)

    def test_q4_k_matches_the_block_layout(self):
        self.check(Q4_K, 144, (0, 2), decode_q4_k, 37, 768)

    def test_q6_k_matches_the_block_layout(self):
        self.check(Q6_K, 210, (208,), decode_q6_k, 29, 512)

    def test_a_single_block_row(self):
        self.check(Q4_K, 144, (0, 2), decode_q4_k, 3, 256)

    def gemv(self, blocks, x, rows, k, weight_type, library):
        root = Path(self.directory.name)
        source, vector, result = root / "w.bin", root / "x.bin", root / "y.bin"
        source.write_bytes(blocks.tobytes())
        vector.write_bytes(x.astype(np.float16).tobytes())
        run = subprocess.run(
            [str(root / "metal_run"), str(root / library), "qwen_gemv_q4_k_m",
             "--grid", f"{(rows + 3) // 4},1,1", "--threads", "128,1,1",
             "--buf", f"0:-:{rows * 2}", "--buf", f"1:{vector}", "--buf", f"2:{source}",
             "--const", "3:" + struct.pack("<I", k).hex(), "--const", "4:" + struct.pack("<I", rows).hex(),
             "--buf", f"5:-:{rows * 4}", "--const", "6:" + struct.pack("<I", 0).hex(),
             "--const", "7:" + struct.pack("<I", weight_type).hex(), "--dump", f"0:{result}"],
            capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr)
        return np.frombuffer(result.read_bytes(), np.float16)[:rows].astype(np.float64)

    def check_gemv(self, weight_type, size, offsets, decode, rows, k):
        rng = np.random.default_rng(100 + weight_type)
        blocks = random_blocks(rng, rows * (k // 256), size, offsets)
        x = rng.normal(0, 1, k).astype(np.float16)
        weights = decode(blocks).reshape(rows, k).astype(np.float16).astype(np.float64)
        expected = (weights * x.astype(np.float64)).sum(axis=1)
        ordinary = self.gemv(blocks, x, rows, k, weight_type, "k.metallib")
        np.testing.assert_allclose(ordinary, expected, rtol=2e-3, atol=0.05)
        for library in ("kivi.metallib", "qwen_kivi.metallib"):
            with self.subTest(library=library):
                np.testing.assert_array_equal(self.gemv(blocks, x, rows, k, weight_type, library), ordinary)

    def test_the_decode_product_reads_every_q4_k_scale_and_minimum(self):
        # Random scale bytes use both layouts of the 6-bit fields (groups 0-3 and 4-7); 37 rows leave a
        # threadgroup of four rows partly empty.
        self.check_gemv(Q4_K, 144, (0, 2), decode_q4_k, 37, 768)

    def test_the_decode_product_of_q6_k_blocks(self):
        self.check_gemv(Q6_K, 210, (208,), decode_q6_k, 29, 512)

    def direct_f16_gemm(self, kernel, token_tile, output_tile, free_running=False):
        root = Path(self.directory.name)
        a_path, w_path, result_path = root / "a.bin", root / "w.bin", root / "c.bin"
        rng = np.random.default_rng(20261230)
        m, n, k = 129, 65, 256
        a = rng.normal(0, 0.1, (m, k)).astype(np.float16)
        w = rng.normal(0, 0.1, (n, k)).astype(np.float16)
        a_path.write_bytes(a.tobytes())
        w_path.write_bytes(w.tobytes())
        run = subprocess.run(
            [str(root / "metal_run"), str(root / "kivi_metal4.metallib"), kernel,
             "--grid", f"{(m + token_tile - 1) // token_tile},"
                       f"{(n + output_tile - 1) // output_tile},1",
             "--threads", "128,1,1",
             "--buf", f"0:-:{m * n * 2}", "--buf", f"1:{a_path}", "--buf", f"2:{w_path}",
             "--const", "3:" + struct.pack("<I", m).hex(),
             "--const", "4:" + struct.pack("<I", n).hex(),
             "--const", "5:" + struct.pack("<I", k).hex(),
             "--buf", f"6:-:{n * 4}", "--const", "7:" + struct.pack("<I", 0).hex(),
             "--const", "8:" + struct.pack("<I", int(free_running)).hex(),
             "--tgmem", f"0:{token_tile * output_tile * 4}",
             "--dump", f"0:{result_path}"],
            capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr)
        result = np.frombuffer(result_path.read_bytes(), np.float16)[:m * n].reshape(m, n)
        return result, a.astype(np.float64) @ w.astype(np.float64).T

    def test_predecoded_f16_tiles_match_64_by_64(self):
        original, product = self.direct_f16_gemm("qwen_gemm_batched_metal4_f16_direct", 64, 64)
        np.testing.assert_allclose(original.astype(np.float64), product, rtol=0, atol=2e-3)
        # 129 x 65 leaves every tile shape whole tiles and partial ones.
        for suffix, token_tile, output_tile in (("", 64, 64), ("_128x32", 128, 32), ("_128x48", 128, 48),
                                                ("_128x64", 128, 64)):
            for free_running in (False, True):
                with self.subTest(tile=f"{token_tile}x{output_tile}", free_running=free_running):
                    result, _ = self.direct_f16_gemm(
                        "qwen_gemm_batched_metal4_f16_direct" + suffix, token_tile, output_tile, free_running)
                    np.testing.assert_array_equal(result, original)

if __name__ == "__main__":
    unittest.main()
