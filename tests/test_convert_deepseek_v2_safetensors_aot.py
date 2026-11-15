import importlib.util
from pathlib import Path
import unittest


MODULE = Path("tools/deepseek_v2_export/convert_safetensors_aot.py")
SPEC = importlib.util.spec_from_file_location("deepseek_v2_export", MODULE)
EXPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPORT)


class DeepseekV2ExportTests(unittest.TestCase):
    def test_v2_contract_and_compact_names(self):
        self.assertEqual(len(EXPORT.expected_targets()), 5291)
        self.assertEqual(EXPORT.target_name("model.layers.0.self_attn.kv_a_proj_with_mqa.weight"),
                         "blk.0.attn.kv_a.weight")
        self.assertEqual(EXPORT.target_name("model.layers.1.mlp.experts.63.down_proj.weight"),
                         "blk.1.moe.e63.down.weight")
        self.assertEqual(EXPORT.target_name("model.layers.26.mlp.shared_experts.gate_proj.weight"),
                         "blk.26.moe.shared.gate.weight")

    def test_v2_rejects_qwen_contract(self):
        with self.assertRaisesRegex(ValueError, "architectures"):
            EXPORT.validate_config({"architectures": ["Qwen2ForCausalLM"]})


if __name__ == "__main__":
    unittest.main()
