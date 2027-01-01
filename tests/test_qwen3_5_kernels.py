"""The Qwen3.5 Metal kernels (engines/qwen3.5/kernels) against the NumPy reference.

Each kernel runs through tests/metal_run.m on random inputs, small and at the real model's sizes, and is
compared with the building blocks of ananke/tools/qwen35_export/reference.py, which are themselves checked
against Hugging Face (ananke/tests/test_convert_qwen35_safetensors_aot.py). Activations are half, so the
inputs are rounded to half first and the tolerances are those of a half result.
"""
import importlib.util
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("numpy is required")

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT.parent / "ananke" / "tools" / "qwen35_export"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(ROOT.parent / "ananke" / "tools" / "qwen_export"))
SPEC = importlib.util.spec_from_file_location("qwen35_reference", TOOLS / "reference.py")
reference = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reference)

REAL = dict(heads=24, kv_heads=4, head_dim=256, rotary=64, theta=1e7, k_heads=16, v_heads=48, k_dim=128,
            v_dim=128, eps=1e-6, taps=4)
SMALL = dict(heads=4, kv_heads=2, head_dim=64, rotary=16, theta=1e4, k_heads=2, v_heads=4, k_dim=16,
             v_dim=16, eps=1e-6, taps=4)


def half(array):
    """Values rounded to half precision and back, as the kernels see them."""
    return np.asarray(array, dtype=np.float32).astype(np.float16).astype(np.float32)


class KernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        try:
            subprocess.run(["xcrun", "-sdk", "macosx", "metal", "-O3", "-c",
                            str(ROOT / "engines/qwen3.5/kernels/qwen3_5.metal"), "-o", str(root / "k.air")],
                           check=True, capture_output=True)
            subprocess.run(["xcrun", "-sdk", "macosx", "metallib", str(root / "k.air"), "-o", str(root / "k.metallib")],
                           check=True, capture_output=True)
            subprocess.run(["xcrun", "--sdk", "macosx", "clang", "-fobjc-arc", "-O2", str(ROOT / "tests/metal_run.m"),
                            "-framework", "Metal", "-framework", "Foundation", "-o", str(root / "metal_run")],
                           check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError) as error:
            raise unittest.SkipTest("the Metal toolchain is not available: %s" % error)
        cls.library, cls.runner = root / "k.metallib", root / "metal_run"
        cls.counter = 0
        # The Metal 4 build also has the tensor kernels; without that toolchain their tests are skipped.
        cls.tensor_library = root / "k4.metallib"
        try:
            subprocess.run(["xcrun", "-sdk", "macosx", "metal", "-std=metal4.0", "-DQWEN_METAL_USE_TENSOR", "-O3",
                            "-c", str(ROOT / "engines/qwen3.5/kernels/qwen3_5.metal"), "-o", str(root / "k4.air")],
                           check=True, capture_output=True)
            subprocess.run(["xcrun", "-sdk", "macosx", "metallib", str(root / "k4.air"), "-o",
                            str(cls.tensor_library)], check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError):
            cls.tensor_library = None

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def run_kernel(self, kernel, grid, threads, buffers, constants, dump, library=None):
        """Runs `kernel`; buffers maps an index to an array (or a byte count of zeros), constants an index to
        bytes; returns the dumped buffers as bytes."""
        root = Path(self.directory.name)
        command = [str(self.runner), str(library or self.library), kernel, "--grid", ",".join(map(str, grid)),
                   "--threads", ",".join(map(str, threads))]
        for index, content in buffers.items():
            if isinstance(content, int):
                command += ["--buf", f"{index}:-:{content}"]
            else:
                KernelTests.counter += 1
                path = root / f"in{KernelTests.counter}.bin"
                path.write_bytes(np.ascontiguousarray(content).tobytes())
                command += ["--buf", f"{index}:{path}"]
        for index, content in constants.items():
            command += ["--const", f"{index}:{content.hex()}"]
        outputs = {}
        for index in dump:
            outputs[index] = root / f"out{index}.bin"
            command += ["--dump", f"{index}:{outputs[index]}"]
        run = subprocess.run(command, capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr)
        return {index: path.read_bytes() for index, path in outputs.items()}

    # ---- convolution ----

    def check_conv(self, channels, taps, steps):
        rng = np.random.default_rng(1)
        kernel = rng.normal(0, 0.5, (channels, taps)).astype(np.float32)
        state = np.zeros((taps - 1, channels), np.float32)
        kernel_state = np.zeros((channels, taps - 1), np.float32)
        for tokens in steps:
            x = half(rng.normal(0, 1, (tokens, channels)))
            expected, state = reference.causal_conv_silu(x, kernel, state)
            result = self.run_kernel(
                "q35_conv_silu", ((channels + 255) // 256, 1, 1), (256, 1, 1),
                {0: tokens * channels * 4, 1: x.astype(np.float16), 2: kernel_state, 3: kernel},
                {4: struct.pack("<III", channels, taps, tokens)}, [0, 2])
            out = np.frombuffer(result[0], np.float32)[:tokens * channels].reshape(tokens, channels)
            np.testing.assert_allclose(out, expected, rtol=1e-4, atol=1e-5)
            kernel_state = np.frombuffer(result[2], np.float32)[:channels * (taps - 1)].reshape(channels, taps - 1).copy()
            np.testing.assert_allclose(kernel_state, state.T, rtol=0, atol=0)

    def test_the_convolution_carries_its_state_between_calls(self):
        self.check_conv(200, 4, [5, 1, 1, 3])

    def test_the_convolution_at_the_real_width(self):
        self.check_conv(REAL["k_heads"] * REAL["k_dim"] * 2 + REAL["v_heads"] * REAL["v_dim"], 4, [7, 1])

    # ---- delta rule ----

    def check_delta(self, d, steps, seed):
        rng = np.random.default_rng(seed)
        channels = 2 * d["k_heads"] * d["k_dim"] + d["v_heads"] * d["v_dim"]
        value_total = d["v_heads"] * d["v_dim"]
        decay = -np.exp(rng.uniform(-1.0, 1.5, d["v_heads"])).astype(np.float32)
        dt_bias = rng.normal(0, 0.5, d["v_heads"]).astype(np.float32)
        norm = rng.normal(1, 0.1, d["v_dim"]).astype(np.float32)
        state = np.zeros((d["v_heads"], d["k_dim"], d["v_dim"]), np.float32)
        kernel_state = np.zeros((d["v_heads"], d["v_dim"], d["k_dim"]), np.float32)
        for tokens in steps:
            conv = rng.normal(0, 1, (tokens, channels)).astype(np.float32)
            alpha, beta_in = half(rng.normal(0, 1, (tokens, d["v_heads"]))), half(rng.normal(0, 1, (tokens, d["v_heads"])))
            z = half(rng.normal(0, 1, (tokens, value_total)))
            query = conv[:, :d["k_heads"] * d["k_dim"]].reshape(tokens, d["k_heads"], d["k_dim"])
            key = conv[:, d["k_heads"] * d["k_dim"]:2 * d["k_heads"] * d["k_dim"]].reshape(tokens, d["k_heads"], d["k_dim"])
            value = conv[:, 2 * d["k_heads"] * d["k_dim"]:].reshape(tokens, d["v_heads"], d["v_dim"])
            log_decay = decay * reference.softplus(alpha + dt_bias)
            expected, state = reference.delta_rule(query, key, value, log_decay, reference.sigmoid(beta_in), state)
            expected = reference.gated_rms_norm(expected, z.reshape(tokens, d["v_heads"], d["v_dim"]), norm, d["eps"])
            params = struct.pack("<IIIIIf", d["k_heads"], d["v_heads"], d["k_dim"], d["v_dim"], tokens, d["eps"])
            normalized = self.run_kernel(
                "q35_delta_normalize", (tokens, d["k_heads"], 1), (max(32, (d["k_dim"] + 31) // 32 * 32), 1, 1),
                {0: conv}, {1: params}, [0])[0]
            normalized = np.frombuffer(normalized, np.float32)[:conv.size].copy()
            scanned = self.run_kernel(
                f"q35_delta_scan_{d['k_dim'] // 8}", (d["v_heads"], 1, 1), ((2 * d["v_dim"] + 31) // 32 * 32, 1, 1),
                {0: tokens * value_total * 4, 1: kernel_state, 2: normalized, 3: alpha.astype(np.float16),
                 4: beta_in.astype(np.float16), 5: decay, 6: dt_bias}, {7: params}, [0, 1])
            result = self.run_kernel(
                "q35_delta_output", (tokens, d["v_heads"], 1), (max(32, (d["v_dim"] + 31) // 32 * 32), 1, 1),
                {0: tokens * value_total * 2, 1: np.frombuffer(scanned[0], np.float32)[:tokens * value_total].copy(),
                 2: z.astype(np.float16), 3: norm}, {4: params}, [0])
            out = np.frombuffer(result[0], np.float16)[:tokens * value_total].astype(np.float32)
            np.testing.assert_allclose(out.reshape(tokens, d["v_heads"], d["v_dim"]), expected, rtol=3e-3, atol=3e-3)
            kernel_state = np.frombuffer(scanned[1], np.float32)[:state.size].reshape(kernel_state.shape).copy()
            np.testing.assert_allclose(kernel_state.transpose(0, 2, 1), state, rtol=2e-4, atol=2e-5)

    def test_the_delta_rule_carries_its_state_between_calls(self):
        self.check_delta(SMALL, [6, 1, 1, 4], 2)

    def test_the_delta_rule_at_the_real_sizes(self):
        self.check_delta(REAL, [5, 1, 1], 3)

    def test_a_value_head_group_of_one_key_head(self):
        self.check_delta(dict(SMALL, k_heads=4, v_heads=4), [3], 4)

    # ---- attention ----

    def check_prep(self, d, tokens, first, atol=2e-3, rope_base=0, positions=None, sections=None,
                   yarn=None):
        rng = np.random.default_rng(5)
        q_in = half(rng.normal(0, 1.5, (tokens, d["heads"], d["head_dim"])))
        k_in = half(rng.normal(0, 1.5, (tokens, d["kv_heads"], d["head_dim"])))
        v_in = half(rng.normal(0, 1, (tokens, d["kv_heads"], d["head_dim"])))
        q_norm = rng.normal(1, 0.2, d["head_dim"]).astype(np.float32)
        k_norm = rng.normal(1, 0.2, d["head_dim"]).astype(np.float32)
        if positions is None:
            positions = np.repeat((rope_base + first + np.arange(tokens))[:, None], 3, axis=1)
        positions = np.asarray(positions, np.int32)
        limits = (3 * sections[1], 3 * sections[2]) if sections else (0, 0)
        expected_q = reference.rope_partial(reference.rmsnorm(q_in, q_norm, d["eps"]), positions, d["rotary"],
                                            d["theta"], sections or (0, 0, 0), yarn)
        expected_k = reference.rope_partial(reference.rmsnorm(k_in, k_norm, d["eps"]), positions, d["rotary"],
                                            d["theta"], sections or (0, 0, 0), yarn)
        if yarn is None:
            yarn_values = (1.0, 0.0, 1.0, 1.0)
        else:
            inverse, scale = reference.yarn_rope(d["rotary"], d["theta"], **yarn)
            correction = d["rotary"] * np.log(
                yarn["original_max_position_embeddings"] /
                (32.0 * 2 * np.pi)) / (2 * np.log(d["theta"]))
            high = np.ceil(d["rotary"] * np.log(
                yarn["original_max_position_embeddings"] / (2 * np.pi)) /
                (2 * np.log(d["theta"])))
            self.assertAlmostEqual(scale, 1.0693147180559945)
            np.testing.assert_allclose(inverse[0], 1.0)
            np.testing.assert_allclose(inverse[-1],
                                       0.5 / d["theta"] ** ((d["rotary"] - 2) / d["rotary"]))
            yarn_values = (yarn["factor"], float(np.floor(correction)), float(high), scale)
        cache_bytes = (first + tokens) * d["kv_heads"] * d["head_dim"] * 2
        result = self.run_kernel(
            "q35_attn_prep", (tokens, d["heads"] + 2 * d["kv_heads"], 1), (32, 1, 1),
            {0: tokens * d["heads"] * d["head_dim"] * 2, 1: q_in.astype(np.float16), 2: k_in.astype(np.float16),
             3: v_in.astype(np.float16), 4: cache_bytes, 5: cache_bytes, 6: q_norm, 7: k_norm, 8: positions},
            {9: struct.pack("<IIIIIIIIffffff", d["heads"], d["kv_heads"], d["head_dim"], d["rotary"], first, tokens,
                            limits[0], limits[1], d["eps"], d["theta"], *yarn_values)}, [0, 4, 5])
        q = np.frombuffer(result[0], np.float16)[:expected_q.size].astype(np.float32).reshape(expected_q.shape)
        keys = np.frombuffer(result[4], np.float16)[:(first + tokens) * d["kv_heads"] * d["head_dim"]].astype(np.float32)
        values = np.frombuffer(result[5], np.float16)[:keys.size].astype(np.float32)
        keys = keys.reshape(first + tokens, d["kv_heads"], d["head_dim"])[first:]
        values = values.reshape(first + tokens, d["kv_heads"], d["head_dim"])[first:]
        np.testing.assert_allclose(q, expected_q, rtol=2e-3, atol=atol)
        np.testing.assert_allclose(keys, expected_k, rtol=2e-3, atol=atol)
        np.testing.assert_array_equal(values, v_in)

    def test_the_queries_and_keys_are_normalized_rotated_and_cached(self):
        self.check_prep(SMALL, 5, 3)

    def test_the_rotation_follows_the_history_offset_and_not_the_cache_slot(self):
        self.check_prep(SMALL, 4, 2, rope_base=57)

    def test_the_multimodal_rotation_turns_pairs_with_the_time_row_or_column(self):
        # The pairs go time, row, column, time, ... until each section runs out. 16 values rotate: 8 pairs.
        positions = reference.mrope_positions([0, 0, 1, 1, 1, 1, 0, 0], [(1, 4, 4)])
        self.check_prep(SMALL, 8, 3, positions=positions, sections=(3, 3, 2))
        # Qwen3.8's sections and sizes; the first position is where the cache is, the angle is the position's.
        self.check_prep(REAL, 8, 0, positions=positions, sections=(11, 11, 10))

    def test_rows_are_copied_over_the_hidden_buffer(self):
        rng = np.random.default_rng(8)
        width, rows, dst, total = 96, 5, 3, 12
        hidden = half(rng.normal(0, 1, (total, width)))
        source = half(rng.normal(0, 1, (rows, width)))
        result = self.run_kernel("q35_copy_rows", ((width + 255) // 256, rows, 1), (256, 1, 1),
                                 {0: hidden.astype(np.float16), 1: source.astype(np.float16)},
                                 {2: struct.pack("<III", width, rows, dst)}, [0])
        expected = hidden.copy()
        expected[dst:dst + rows] = source
        np.testing.assert_array_equal(np.frombuffer(result[0], np.float16)[:total * width].astype(np.float32)
                                      .reshape(total, width), expected)

    def test_a_small_fp16_product(self):
        rng = np.random.default_rng(11)
        k, n, tokens = 320, 48, 5
        x, w = half(rng.normal(0, 1, (tokens, k))), half(rng.normal(0, 0.3, (n, k)))
        result = self.run_kernel("q35_dense_f16", (n, tokens, 1), (32, 1, 1),
                                 {0: tokens * n * 2, 1: x.astype(np.float16), 2: w.astype(np.float16)},
                                 {3: struct.pack("<III", k, n, tokens)}, [0])
        out = np.frombuffer(result[0], np.float16)[:tokens * n].astype(np.float32).reshape(tokens, n)
        np.testing.assert_allclose(out, x @ w.T, rtol=2e-3, atol=2e-3)

    def check_dense_pair(self, k, n, tokens):
        rng = np.random.default_rng(12)
        x = half(rng.normal(0, 1, (tokens, k)))
        weights = [half(rng.normal(0, 0.3, (n, k))) for _ in range(2)]
        result = self.run_kernel("q35_dense_pair_f16", (n, tokens, 2), (320, 1, 1),
                                 {0: tokens * n * 2, 1: tokens * n * 2, 2: x.astype(np.float16),
                                  3: weights[0].astype(np.float16), 4: weights[1].astype(np.float16)},
                                 {5: struct.pack("<III", k, n, tokens)}, [0, 1])
        for index, w in enumerate(weights):
            out = np.frombuffer(result[index], np.float16)[:tokens * n].astype(np.float32).reshape(tokens, n)
            expected = (x.astype(np.float64)[:, None, :] * w.astype(np.float64)[None, :, :]).sum(axis=2)
            np.testing.assert_allclose(out, expected, rtol=2e-3, atol=2e-3)

    def test_two_fp16_products_at_once_at_the_real_width(self):
        self.check_dense_pair(5120, 48, 1)

    def test_two_fp16_products_of_a_width_that_leaves_threads_idle(self):
        self.check_dense_pair(320, 5, 3)

    # ---- RMSNorm of a decoded token ----

    def check_add_norm(self, dim):
        rng = np.random.default_rng(13)
        residual, added = half(rng.normal(0, 3, dim)), half(rng.normal(0, 1, dim))
        weight, eps = rng.normal(1, 0.2, dim).astype(np.float32), 1e-6
        result = self.run_kernel("q35_add_norm", (1, 1, 1), (1024, 1, 1),
                                 {0: residual.astype(np.float16), 1: dim * 2, 2: added.astype(np.float16), 3: weight},
                                 {4: struct.pack("<If", dim, eps)}, [0, 1])
        total = residual + added
        np.testing.assert_array_equal(np.frombuffer(result[0], np.float16)[:dim].astype(np.float32), half(total))
        expected = half(total) / np.sqrt(np.mean(total.astype(np.float64) ** 2) + eps) * weight
        np.testing.assert_allclose(np.frombuffer(result[1], np.float16)[:dim].astype(np.float32), expected,
                                   rtol=2e-3, atol=1e-4)

    def test_the_residual_is_added_and_normalized_at_the_real_width(self):
        self.check_add_norm(5120)

    def test_the_norm_of_a_width_that_leaves_threads_idle(self):
        self.check_add_norm(64)

    def test_the_norm_of_a_width_whose_last_runs_are_short(self):
        self.check_add_norm(3000)

    def test_the_rotation_at_the_real_sizes_and_a_far_position(self):
        self.check_prep(REAL, 3, 1000)
        # Past 100,000 an angle of about 10^5 radians is only good to about 0.01 in float32, in the kernel
        # as in Hugging Face; the reference computes it in float64.
        self.check_prep(REAL, 2, 200000, atol=0.03)

    def test_factor_two_yarn_rotates_qwen_at_512k(self):
        yarn = {"factor": 2.0, "original_max_position_embeddings": 262144}
        positions = np.asarray([[1, 1, 1], [262144, 262144, 262144],
                                [524287, 524287, 524287]], dtype=np.int32)
        self.check_prep(REAL, 3, 0, atol=0.08, positions=positions, sections=(11, 11, 10), yarn=yarn)

    def test_factor_two_yarn_matches_transformers_when_available(self):
        try:
            from transformers.modeling_rope_utils import _compute_yarn_parameters
            from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        except ImportError:
            self.skipTest("transformers is required")
        config = Qwen3_5TextConfig(
            hidden_size=5120, num_attention_heads=24, num_key_value_heads=4, head_dim=256,
            num_hidden_layers=64, intermediate_size=17408, vocab_size=248320,
            max_position_embeddings=524288, partial_rotary_factor=0.25,
            rope_parameters={"rope_type": "yarn", "rope_theta": 1e7,
                             "partial_rotary_factor": 0.25, "factor": 2.0,
                             "original_max_position_embeddings": 262144,
                             "mrope_interleaved": True, "mrope_section": [11, 11, 10]})
        expected, scale = _compute_yarn_parameters(config)
        actual, actual_scale = reference.yarn_rope(
            REAL["rotary"], REAL["theta"], 2.0, 262144)
        np.testing.assert_allclose(actual, expected.numpy(), rtol=1e-6)
        self.assertAlmostEqual(actual_scale, scale, places=7)

    def check_flash_attention(self, d, tokens, first, seed):
        """q35_attention_flash gives what the reference gives, for a batch of tokens."""
        rng = np.random.default_rng(seed)
        total = first + tokens
        q = half(rng.normal(0, 1, (tokens, d["heads"], d["head_dim"])))
        keys = half(rng.normal(0, 1, (total, d["kv_heads"], d["head_dim"])))
        values = half(rng.normal(0, 1, (total, d["kv_heads"], d["head_dim"])))
        gate = half(rng.normal(0, 1, (tokens, d["heads"], d["head_dim"])))
        expected = reference.attend(q, keys, values, gate, first)
        result = self.run_kernel(
            f"q35_attention_flash_{d['head_dim']}",
            ((tokens + 31) // 32, d["heads"] * (2 if d["head_dim"] == 256 else 1), 1), (128, 1, 1),
            {0: expected.size * 2, 1: q.astype(np.float16), 2: keys.astype(np.float16), 3: values.astype(np.float16),
             4: gate.astype(np.float16)},
            {5: struct.pack("<IIIII", d["heads"], d["kv_heads"], d["head_dim"], first, tokens)}, [0])
        out = np.frombuffer(result[0], np.float16)[:expected.size].astype(np.float32).reshape(expected.shape)
        np.testing.assert_allclose(out, expected, rtol=3e-3, atol=3e-3)

    def test_flash_attention_over_a_prompt(self):
        self.check_flash_attention(SMALL, 9, 0, 21)
        self.check_flash_attention(SMALL, 70, 0, 22)  # three blocks of queries, the last one short

    def test_flash_attention_for_a_chunk_after_a_cache(self):
        self.check_flash_attention(SMALL, 33, 37, 23)  # keys before the first query and a tile ending mid-block
        self.check_flash_attention(SMALL, 5, 200, 24)

    def test_flash_attention_with_one_query(self):
        self.check_flash_attention(SMALL, 1, 0, 25)
        self.check_flash_attention(SMALL, 1, 16, 26)  # the tile boundary falls right after the query

    def test_flash_attention_at_the_real_sizes(self):
        self.check_flash_attention(REAL, 40, 100, 27)
        self.check_flash_attention(REAL, 129, 0, 28)

    def test_flash_attention_for_the_tiny_model(self):
        tiny = dict(SMALL, heads=4, kv_heads=2, head_dim=32)
        self.check_flash_attention(tiny, 50, 7, 29)

    def tensor_flash(self, q, keys, values, gate, first):
        """q35_attention_flash_tensor over dense keys and values [position][4][256]."""
        if self.tensor_library is None:
            self.skipTest("the Metal 4 tensor kernels did not compile")
        tokens = len(q)
        result = self.run_kernel(
            "q35_attention_flash_tensor", ((tokens + 31) // 32, 24, 1), (256, 1, 1),
            {0: q.size * 2, 1: q.astype(np.float16), 2: keys.astype(np.float16), 3: values.astype(np.float16),
             4: gate.astype(np.float16)},
            {5: struct.pack("<IIIII", 24, 4, 256, first, tokens)}, [0], library=self.tensor_library)
        return np.frombuffer(result[0], np.float16)[:q.size].astype(np.float32).reshape(q.shape)

    def test_tensor_flash_attention_is_as_close_to_the_reference_as_the_simd_kernel(self):
        # A full block with unmasked tiles, partial blocks, keys among the queries and unaligned starts.
        for tokens, first, seed in ((40, 100, 30), (129, 0, 31), (33, 37, 32), (1, 16, 33), (70, 4160, 34)):
            with self.subTest(tokens=tokens, first=first):
                rng = np.random.default_rng(seed)
                total = first + tokens
                q = half(rng.normal(0, 1, (tokens, 24, 256)))
                keys = half(rng.normal(0, 1, (total, 4, 256)))
                values = half(rng.normal(0, 1, (total, 4, 256)))
                gate = half(rng.normal(0, 1, (tokens, 24, 256)))
                expected = reference.attend(q, keys, values, gate, first)
                actual = self.tensor_flash(q, keys, values, gate, first)
                np.testing.assert_allclose(actual, expected, rtol=3e-3, atol=3e-3)
                result = self.run_kernel(
                    "q35_attention_flash_256", ((tokens + 31) // 32, 48, 1), (128, 1, 1),
                    {0: expected.size * 2, 1: q.astype(np.float16), 2: keys.astype(np.float16),
                     3: values.astype(np.float16), 4: gate.astype(np.float16)},
                    {5: struct.pack("<IIIII", 24, 4, 256, first, tokens)}, [0])
                simd = np.frombuffer(result[0], np.float16)[:expected.size].astype(np.float32).reshape(expected.shape)
                # The two add their products in a different order: about a unit in the last place of a half
                # apart where they differ, and no further from the reference.
                np.testing.assert_allclose(actual, simd, rtol=2.0 ** -10, atol=1e-4)
                error = np.sqrt(np.mean((actual - expected) ** 2)), np.sqrt(np.mean((simd - expected) ** 2))
                self.assertLessEqual(error[0], error[1] * 1.01)

    def check_split_attention(self, d, tokens, first, chunk, seed):
        """q35_attention_split and q35_attention_merge give what the reference gives."""
        rng = np.random.default_rng(seed)
        total = first + tokens
        q = half(rng.normal(0, 1, (tokens, d["heads"], d["head_dim"])))
        keys = half(rng.normal(0, 1, (total, d["kv_heads"], d["head_dim"])))
        values = half(rng.normal(0, 1, (total, d["kv_heads"], d["head_dim"])))
        gate = half(rng.normal(0, 1, (tokens, d["heads"], d["head_dim"])))
        expected = reference.attend(q, keys, values, gate, first)
        splits = (total + chunk - 1) // chunk
        constants = {4: struct.pack("<IIIIIII", d["heads"], d["kv_heads"], d["head_dim"], first, tokens, splits, chunk)}
        partial_bytes = tokens * d["heads"] * splits * (d["head_dim"] + 2) * 4
        partials = self.run_kernel(
            f"q35_attention_split_{d['heads'] // d['kv_heads']}_{d['head_dim'] // 32}", (splits, d["kv_heads"], tokens),
            (256, 1, 1),
            {0: partial_bytes, 1: q.astype(np.float16), 2: keys.astype(np.float16), 3: values.astype(np.float16)},
            constants, [0])[0]
        result = self.run_kernel(
            "q35_attention_merge", (tokens, d["heads"], 1), (256, 1, 1),
            {0: expected.size * 2, 1: np.frombuffer(partials, np.float32).copy(), 2: gate.astype(np.float16)},
            {3: constants[4]}, [0])
        out = np.frombuffer(result[0], np.float16)[:expected.size].astype(np.float32).reshape(expected.shape)
        np.testing.assert_allclose(out, expected, rtol=3e-3, atol=3e-3)

    def test_split_attention_for_one_token_after_a_long_cache(self):
        self.check_split_attention(REAL, 1, 3000, 256, 11)
        self.check_split_attention(REAL, 1, 1300, 256, 16)  # 6 ranges: the merge takes four and then two

    def test_split_attention_over_ranges_of_several_tiles(self):
        # 2,101 positions in ranges of 1,024: four tiles, four tiles and a short one, a maximum carried between them.
        self.check_split_attention(REAL, 1, 2100, 1024, 17)

    def test_split_attention_with_a_range_that_is_not_whole(self):
        self.check_split_attention(REAL, 1, 1000, 504, 12)  # 1001 positions: ranges of 504 and 497

    def test_split_attention_for_several_tokens_whose_later_ranges_are_empty(self):
        # The first of 3 tokens sees 801 positions and the last 803; with ranges of 400 the third is
        # short of the last range and nothing of the first reaches it.
        self.check_split_attention(REAL, 3, 798, 400, 13)
        self.check_split_attention(SMALL, 4, 5, 8, 14)

    def test_split_attention_over_a_cache_of_one_position(self):
        self.check_split_attention(SMALL, 1, 0, 8, 15)
        self.check_split_attention(SMALL, 1, 0, 16, 18)  # as the engine asks: one range of 16

    def test_split_attention_for_the_tiny_model(self):
        tiny = dict(SMALL, heads=4, kv_heads=2, head_dim=32)
        self.check_split_attention(tiny, 1, 19, 256, 19)
        self.check_split_attention(tiny, 3, 600, 256, 20)

    def packed_cache(self, keys, values, steps):
        width, group = 1024, 128
        block_bytes = group * (group + 4)
        plane_bytes = group * width * 2 + ((len(keys) + group - 1) // group) * 8 * block_bytes
        cache = [np.zeros(plane_bytes, np.uint8), np.zeros(plane_bytes, np.uint8)]
        first = 0
        for tokens in steps:
            incoming = [x[first:first + tokens].astype(np.float16) for x in (keys, values)]
            constants = struct.pack("<IIII", 4, 256, first, tokens)
            completed = (first + tokens) // group - first // group
            if completed:
                out = self.run_kernel(
                    "q35_kivi_pack_keys", (width, completed, 1), (32, 1, 1),
                    {0: cache[0], 1: incoming[0]}, {2: constants}, [0])
                cache[0] = np.frombuffer(out[0], np.uint8).copy()
            out = self.run_kernel(
                "q35_kivi_append", (tokens, 8, 1), (32, 1, 1),
                {0: cache[0], 1: cache[1], 2: incoming[0], 3: incoming[1]}, {4: constants}, [0, 1])
            cache = [np.frombuffer(out[i], np.uint8).copy() for i in (0, 1)]
            first += tokens
        expected = [x.copy().reshape(-1, width) for x in (keys, values)]
        for value, original in enumerate((keys, values)):
            packed = max(0, first - group) if value else first // group * group
            for begin in range(0, packed, group):
                count = min(group, packed - begin)
                for channel in range(0, width, group):
                    x = original.reshape(-1, width)[begin:begin + count, channel:channel + group]
                    axis = 1 if value else 0
                    lo = x.min(axis=axis).astype(np.float16).astype(np.float32)
                    step = ((x.max(axis=axis) - lo) / 255).astype(np.float16).astype(np.float32)
                    affine = np.stack((step, lo), axis=-1).astype(np.float16)
                    divide = np.where(step == 0, 1, step)
                    scaled = ((x - (lo[:, None] if value else lo)) /
                              (divide[:, None] if value else divide))
                    codes = np.clip(np.floor(scaled + 0.5), 0, 255).astype(np.uint8)
                    position = group * width * 2 + (begin // group * 8 + channel // group) * block_bytes
                    actual = cache[value][position:position + block_bytes]
                    np.testing.assert_array_equal(
                        np.frombuffer(actual[:512], np.float16).reshape(group, 2)[:len(affine)], affine)
                    stored = actual[512:].reshape(group, group)[:count]
                    different = stored != codes
                    # Metal's approximate division can choose the other adjacent code at a half-step.
                    self.assertLessEqual(np.abs(stored.astype(np.int16) - codes).max(), 1)
                    np.testing.assert_allclose(
                        (scaled - np.floor(scaled))[different], 0.5, rtol=0, atol=3e-5)
                    decoded = (stored.astype(np.float32) *
                               (step[:, None] if value else step) + (lo[:, None] if value else lo))
                    expected[value][begin:begin + count, channel:channel + group] = half(decoded)
        return cache, [x.reshape(original.shape) for x, original in zip(expected, (keys, values))]

    def test_kivi_pack_across_tail_wraps_and_constant_channels(self):
        rng = np.random.default_rng(87)
        keys = half(rng.normal(size=(2177, 4, 256)))
        values = half(rng.normal(size=keys.shape))
        keys[:, 0, :4] = 0.25
        values[:, 1, 128:] = -0.5
        caches = []
        for steps in ((127, 1, 1, 2048), (2048, 129)):
            with self.subTest(steps=steps):
                caches.append(self.packed_cache(keys, values, steps)[0])
        for plane in (0, 1):
            np.testing.assert_array_equal(caches[0][plane], caches[1][plane])

    def test_kivi_split_and_flash_match_the_quantized_reference(self):
        rng = np.random.default_rng(88)
        for steps, tokens in (((127,), 1), ((128,), 3), ((128, 1), 8), ((129, 144), 33),
                              ((512, 7), 70), ((32768,), 1)):
            with self.subTest(steps=steps, tokens=tokens):
                first = sum(steps)
                keys = half(rng.normal(size=(first + tokens, 4, 256)))
                values = half(rng.normal(size=keys.shape))
                cache, (quantized_k, quantized_v) = self.packed_cache(keys, values, steps)
                q = half(rng.normal(size=(tokens, 24, 256)))
                gate = half(rng.normal(size=q.shape))
                expected = reference.attend(q, quantized_k, quantized_v, gate, first)
                if tokens <= 8:
                    chunk = 256 if first >= 32768 else 128
                    splits = (first + tokens + chunk - 1) // chunk
                    params = struct.pack("<IIIIIII", 24, 4, 256, first, tokens, splits, chunk)
                    partials = self.run_kernel(
                        "q35_kivi_split", (splits, 4, tokens), (256, 1, 1),
                        {0: tokens * 24 * splits * 258 * 4, 1: q.astype(np.float16),
                         2: cache[0], 3: cache[1], 4: keys[first:].astype(np.float16),
                         5: values[first:].astype(np.float16)}, {6: params}, [0])[0]
                    result = self.run_kernel(
                        "q35_attention_merge", (tokens, 24, 1), (256, 1, 1),
                        {0: expected.size * 2, 1: np.frombuffer(partials, np.float32),
                         2: gate.astype(np.float16)}, {3: params}, [0])
                else:
                    result = self.run_kernel(
                        "q35_kivi_flash", ((tokens + 31) // 32, 48, 1), (128, 1, 1),
                        {0: expected.size * 2, 1: q.astype(np.float16), 2: cache[0], 3: cache[1],
                         4: gate.astype(np.float16), 5: keys[first:].astype(np.float16),
                         6: values[first:].astype(np.float16)},
                        {7: struct.pack("<IIIII", 24, 4, 256, first, tokens)}, [0])
                actual = np.frombuffer(result[0], np.float16).astype(np.float32).reshape(expected.shape)
                np.testing.assert_allclose(actual, expected, rtol=3e-3, atol=3e-3)
                if tokens > 8 and self.tensor_library is not None:
                    # The batch path: the packed history expanded once, the chunk's rows after it.
                    dense = self.run_kernel(
                        "q35_kivi_expand", (first, 1, 1), (256, 1, 1),
                        {0: (first + tokens) * 1024 * 2, 1: (first + tokens) * 1024 * 2, 2: cache[0], 3: cache[1]},
                        {4: struct.pack("<IIII", 4, 256, first, 0)}, [0, 1])
                    dense = [np.frombuffer(dense[i], np.float16)[:(first + tokens) * 1024].copy() for i in (0, 1)]
                    for plane, quantized, incoming in ((0, quantized_k, keys), (1, quantized_v, values)):
                        history = dense[plane][:first * 1024].astype(np.float32).reshape(first, 4, 256)
                        # Metal may fuse the affine product and sum: a unit in the last place of a half.
                        np.testing.assert_allclose(history, quantized[:first], rtol=1.1e-3, atol=1e-4)
                        dense[plane][first * 1024:] = incoming[first:].astype(np.float16).reshape(-1)
                    staged = [x.astype(np.float32).reshape(first + tokens, 4, 256) for x in dense]
                    actual = self.tensor_flash(q, staged[0], staged[1], gate, first)
                    np.testing.assert_allclose(actual, expected, rtol=3e-3, atol=3e-3)


if __name__ == "__main__":
    unittest.main()
