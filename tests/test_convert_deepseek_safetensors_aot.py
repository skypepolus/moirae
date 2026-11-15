import importlib.util
import json
import struct
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None


ROOT = Path(__file__).resolve().parents[1]
CONVERTER_PATH = ROOT / "tools/qwen_export/convert_deepseek_safetensors_aot.py"


@unittest.skipIf(np is None, "numpy is required for the Safetensors converter test")
class ConvertDeepSeekSafetensorsAotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("converter", CONVERTER_PATH)
        cls.converter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.converter)

    def make_source_names(self):
        names = ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"]
        suffixes = [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.q_proj.bias",
            "self_attn.k_proj.weight",
            "self_attn.k_proj.bias",
            "self_attn.v_proj.weight",
            "self_attn.v_proj.bias",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ]
        for layer in range(64):
            names.extend(f"model.layers.{layer}.{suffix}" for suffix in suffixes)
        return names

    def write_fixture(self, directory):
        config = dict(self.converter.EXPECTED_CONFIG)
        (directory / "config.json").write_text(json.dumps(config))
        names = self.make_source_names()
        header = {"__metadata__": {"format": "pt"}}
        payload = bytearray()
        for index, name in enumerate(names):
            start = len(payload)
            value = np.array([1.5 + index], dtype="<f4")
            payload.extend((value.view("<u4") >> 16).astype("<u2").tobytes())
            header[name] = {"dtype": "BF16", "shape": [1], "data_offsets": [start, start + 2]}
        encoded_header = json.dumps(header, separators=(",", ":")).encode()
        shard = directory / "model-00001-of-000001.safetensors"
        shard.write_bytes(struct.pack("<Q", len(encoded_header)) + encoded_header + payload)
        (directory / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {name: shard.name for name in names}
        }))

    def test_converts_bf16_and_maps_tensor_names(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            self.write_fixture(directory)
            output = directory / "weights.aot"
            self.converter.convert(directory, output, 1024)

            with output.open("rb") as file:
                magic, version, count, _, total_size, _ = struct.unpack("<4sIIIQQ", file.read(32))
                entries = [
                    struct.unpack("<40sIIQQ", file.read(64))
                    for _ in range(count)
                ]
                file.seek(next(entry[3] for entry in entries if entry[0].startswith(b"blk.0.attn_q.weight")))
                matrix_value = struct.unpack("<e", file.read(2))[0]
                file.seek(next(entry[3] for entry in entries if entry[0].startswith(b"blk.0.attn_norm.weight")))
                norm_value = struct.unpack("<f", file.read(4))[0]

            self.assertEqual(magic, b"AOTW")
            self.assertEqual(version, 1)
            self.assertEqual(count, 771)
            self.assertEqual(total_size % 16384, 0)
            self.assertEqual(matrix_value, 6.5)
            self.assertEqual(norm_value, 4.5)
            self.assertTrue(all(entry[3] % 16384 == 0 for entry in entries))


if __name__ == "__main__":
    unittest.main()
