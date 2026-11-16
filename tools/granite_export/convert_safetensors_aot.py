#!/usr/bin/env python3
"""Convert Granite 4.2 8B BF16 Safetensors into Moirae FP16 AOT weights.

Granite uses the same tensor layout as the Qwen-shaped converter, without
attention biases, so this reuses it with Granite's expected configuration.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen_export"))
import convert_deepseek_safetensors_aot as base  # noqa: E402

base.EXPECTED_CONFIG = {
    "architectures": ["GraniteForCausalLM"],
    "model_type": "granite",
    "hidden_size": 4096,
    "intermediate_size": 12800,
    "num_hidden_layers": 40,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "vocab_size": 100352,
    "rope_theta": 10000000,
    "rms_norm_eps": 1e-5,
    "attention_bias": False,
    "mlp_bias": False,
    "tie_word_embeddings": False,
    # The engine hard-codes these; a different value needs kernel changes.
    "attention_multiplier": 0.0078125,
    "embedding_multiplier": 1.0,
    "logits_scaling": 1.0,
    "residual_multiplier": 1.0,
}
base.TENSORS_PER_LAYER = 9


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chunk-mib", type=int, default=64)
    args = parser.parse_args()
    try:
        base.convert(args.input_dir, args.output, args.chunk_mib * 1024 * 1024)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Conversion failed: {error}") from error
    print(f"Export completed: {args.output}")


if __name__ == "__main__":
    main()
