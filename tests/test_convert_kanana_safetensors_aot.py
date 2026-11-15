import importlib.util
from pathlib import Path
import unittest


MODULE = Path("tools/kanana_export/convert_safetensors_aot.py")
SPEC = importlib.util.spec_from_file_location("kanana_export", MODULE)
EXPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPORT)


class KananaExportTests(unittest.TestCase):
    def test_contract_and_compact_names(self):
        self.assertEqual(len(EXPORT.expected_targets()), 18625)
        self.assertEqual(EXPORT.target_name("model.layers.1.mlp.gate.e_score_correction_bias"),
                         "blk.1.moe.router.bias")
        self.assertEqual(EXPORT.target_name("model.layers.47.mlp.experts.127.down_proj.weight"),
                         "blk.47.moe.e127.down.weight")
        self.assertEqual(EXPORT.expected_shape("model.layers.3.self_attn.o_proj.weight"), [2048, 4096])
        self.assertEqual(EXPORT.expected_shape("model.layers.3.mlp.gate.weight"), [128, 2048])
        self.assertEqual(EXPORT.expected_shape("model.layers.0.mlp.gate_proj.weight"), [6144, 2048])

    def test_rejects_other_contracts(self):
        config = dict(EXPORT.CONTRACT)
        EXPORT.validate_config(config)
        for key, value in (("architectures", ["DeepseekV2ForCausalLM"]),
                           ("rope_scaling", {"type": "yarn"}), ("norm_topk_prob", False),
                           ("routed_scaling_factor", 1.0)):
            with self.assertRaisesRegex(ValueError, key):
                EXPORT.validate_config(dict(config, **{key: value}))
        with self.assertRaisesRegex(ValueError, "n_group"):
            EXPORT.validate_config({k: v for k, v in config.items() if k != "n_group"})


if __name__ == "__main__":
    unittest.main()
