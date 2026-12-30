"""Guards the Gemma 4 31B spec freeze (engines/gemma-4-31b/SPEC.md).

Cross-checks include/gemma4_config.h against the ananke converter's
EXPECTED_TEXT_CONFIG and tensor-name mapping, and re-derives the layer
pattern and RoPE inverse frequencies from the frozen formulas. These
tests need no model files.
"""
import importlib.util
import math
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
HEADER = (ROOT / "include" / "gemma4_config.h").read_text(encoding="utf-8")

_CONVERTER_PATH = WORKSPACE / "ananke" / "tools" / "gemma4_export" / "convert_safetensors_aot.py"
_SPEC = importlib.util.spec_from_file_location("convert_safetensors_aot", _CONVERTER_PATH)
converter = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(converter)

# The upstream layer_types for gemma-4-31B-it: full attention every sixth
# layer, 0-based (5, 11, ..., 59). GEMMA4_IS_FULL must encode this.
LAYER_TYPES = ["sliding_attention"] * 60
for _i in range(5, 60, 6):
    LAYER_TYPES[_i] = "full_attention"


def header_int(name):
    match = re.search(rf"#define\s+{name}\s+(\d+)\b", HEADER)
    assert match, f"{name} not defined in gemma4_config.h"
    return int(match.group(1))


def header_float(name):
    match = re.search(rf"#define\s+{name}\s+([0-9.eE+-]+)f?\b", HEADER)
    assert match, f"{name} not defined in gemma4_config.h"
    return float(match.group(1))


class ConfigFreezeTests(unittest.TestCase):
    def test_header_constants_match_converter_expectations(self):
        expected = converter.EXPECTED_TEXT_CONFIG
        self.assertEqual(header_int("GEMMA4_LAYERS"), expected["num_hidden_layers"])
        self.assertEqual(header_int("GEMMA4_HIDDEN"), expected["hidden_size"])
        self.assertEqual(header_int("GEMMA4_MLP"), expected["intermediate_size"])
        self.assertEqual(header_int("GEMMA4_HEADS"), expected["num_attention_heads"])
        self.assertEqual(header_int("GEMMA4_SLIDING_KV_HEADS"), expected["num_key_value_heads"])
        self.assertEqual(header_int("GEMMA4_FULL_KV_HEADS"), expected["num_global_key_value_heads"])
        self.assertEqual(header_int("GEMMA4_SLIDING_HEAD_DIM"), expected["head_dim"])
        self.assertEqual(header_int("GEMMA4_FULL_HEAD_DIM"), expected["global_head_dim"])
        self.assertEqual(header_int("GEMMA4_VOCAB"), expected["vocab_size"])
        self.assertEqual(header_int("GEMMA4_SLIDING_WINDOW"), expected["sliding_window"])
        self.assertAlmostEqual(header_float("GEMMA4_RMS_EPS"), expected["rms_norm_eps"])
        self.assertAlmostEqual(header_float("GEMMA4_FINAL_LOGIT_SOFCAP"), expected["final_logit_softcapping"])
        rope = converter.EXPECTED_ROPE
        self.assertAlmostEqual(header_float("GEMMA4_SLIDING_ROPE_THETA"), rope["sliding_attention"]["rope_theta"])
        self.assertAlmostEqual(header_float("GEMMA4_FULL_ROPE_THETA"), rope["full_attention"]["rope_theta"])
        self.assertAlmostEqual(header_float("GEMMA4_FULL_PARTIAL_ROTARY_FACTOR"),
                               rope["full_attention"]["partial_rotary_factor"])

    def test_layer_pattern_and_geometry(self):
        full = [i for i, t in enumerate(LAYER_TYPES) if t == "full_attention"]
        self.assertEqual(full, [5, 11, 17, 23, 29, 35, 41, 47, 53, 59])
        self.assertEqual(len(full), 10)
        self.assertEqual(LAYER_TYPES.count("sliding_attention"), 50)
        for layer, layer_type in enumerate(LAYER_TYPES):
            is_full = (layer % 6) == 5  # GEMMA4_IS_FULL
            self.assertEqual(is_full, layer_type == "full_attention", f"layer {layer}")
            head_dim = header_int("GEMMA4_FULL_HEAD_DIM") if is_full else header_int("GEMMA4_SLIDING_HEAD_DIM")
            kv_heads = header_int("GEMMA4_FULL_KV_HEADS") if is_full else header_int("GEMMA4_SLIDING_KV_HEADS")
            _, q_shape, _ = converter.target_and_shape(
                f"model.language_model.layers.{layer}.self_attn.q_proj.weight", LAYER_TYPES)
            _, k_shape, _ = converter.target_and_shape(
                f"model.language_model.layers.{layer}.self_attn.k_proj.weight", LAYER_TYPES)
            self.assertEqual(q_shape, [header_int("GEMMA4_HEADS") * head_dim, header_int("GEMMA4_HIDDEN")])
            self.assertEqual(k_shape, [kv_heads * head_dim, header_int("GEMMA4_HIDDEN")])
            if is_full:
                with self.assertRaises(ValueError):
                    converter.target_and_shape(
                        f"model.language_model.layers.{layer}.self_attn.v_proj.weight", LAYER_TYPES)
            else:
                _, v_shape, _ = converter.target_and_shape(
                    f"model.language_model.layers.{layer}.self_attn.v_proj.weight", LAYER_TYPES)
                self.assertEqual(v_shape, k_shape)

    def test_manifest_has_832_unique_tensors(self):
        suffixes = [
            "input_layernorm.weight", "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight",
            "layer_scalar", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
            "self_attn.o_proj.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight",
            "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
        ]
        targets = ["token_embd.weight", "output_norm.weight"]
        for layer, layer_type in enumerate(LAYER_TYPES):
            for suffix in suffixes:
                name, _, _ = converter.target_and_shape(
                    f"model.language_model.layers.{layer}.{suffix}", LAYER_TYPES)
                targets.append(name)
            if layer_type == "sliding_attention":
                name, _, _ = converter.target_and_shape(
                    f"model.language_model.layers.{layer}.self_attn.v_proj.weight", LAYER_TYPES)
                targets.append(name)
        self.assertEqual(len(targets), 2 + 50 * 14 + 10 * 13)
        self.assertEqual(len(targets), 832)
        self.assertEqual(len(set(targets)), len(targets))

    def test_rope_inv_freq_formulas(self):
        def sliding(pair):
            return 10000.0 ** (-(2 * pair) / 256)
        def full(pair):
            return 0.0 if pair >= 64 else 1000000.0 ** (-(2 * pair) / 512)

        self.assertEqual(header_int("GEMMA4_FULL_ROTATED_PAIRS"), 64)
        self.assertEqual(header_int("GEMMA4_FULL_NOPE_PAIRS"), 192)
        self.assertEqual(64 + 192, header_int("GEMMA4_FULL_HEAD_DIM") // 2)
        self.assertEqual(header_int("GEMMA4_SLIDING_HEAD_DIM") // 2, 128)
        self.assertAlmostEqual(sliding(0), 1.0)
        self.assertLess(sliding(127), sliding(0))
        self.assertAlmostEqual(full(0), 1.0)
        self.assertLess(full(63), full(0))
        self.assertEqual(full(64), 0.0)
        self.assertEqual(full(255), 0.0)

    def test_embed_scale_and_context_policy(self):
        self.assertAlmostEqual(header_float("GEMMA4_EMBED_SCALE"), math.sqrt(5376), places=5)
        self.assertLess(header_int("GEMMA4_INITIAL_CONTEXT_CAP"), header_int("GEMMA4_NATIVE_MAX_POSITION"))
        self.assertGreaterEqual(header_int("GEMMA4_INITIAL_CONTEXT_CAP"), header_int("GEMMA4_SLIDING_WINDOW"))


if __name__ == "__main__":
    unittest.main()