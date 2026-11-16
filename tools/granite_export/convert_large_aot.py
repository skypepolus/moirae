#!/usr/bin/env python3
"""Convert the larger dense models (80 layers, hidden 8192) into Moirae FP16 or Q8_0 AOT weights.

These run on the Granite 4.2 engine. Their FP16 weights (about 140 GB) are an
intermediate for tools/moirae_quantize.c rather than something to run.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen_export"))
import convert_deepseek_safetensors_aot as base  # noqa: E402

COMMON = {
    "hidden_size": 8192,
    "num_hidden_layers": 80,
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "tie_word_embeddings": False,
}
# Per-model values; they must agree with include/granite_config.h.
# The second item is the tensor count per layer (9 weights, plus q/k/v biases for Qwen);
# the third an MLP width to pad to (see MLP_PADDED_SIZE in the base converter).
MODELS = {
    "r1-llama-70b": ({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "intermediate_size": 28672,
        "vocab_size": 128256,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        # Implemented by the engine's RoPE kernels with exactly these values.
        "rope_scaling": {"factor": 8.0, "high_freq_factor": 4.0, "low_freq_factor": 1.0,
                         "original_max_position_embeddings": 8192, "rope_type": "llama3"},
        "attention_bias": False,
        "mlp_bias": False,
    }, 9, None),
    "qwen-72b": ({
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "intermediate_size": 29568,
        "vocab_size": 152064,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
    # 29568 is 115.5 K-quant blocks; the engine is built for 29696.
    }, 12, 29696),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chunk-mib", type=int, default=64)
    parser.add_argument("--precision", choices=base.PRECISIONS, default="fp16",
                        help="matrix format; q8_0-as-fp16 writes the Q8_0 values as FP16 for testing")
    args = parser.parse_args()
    config, tensors_per_layer, mlp_padded = MODELS[args.model]
    base.MLP_PADDED_SIZE = mlp_padded
    base.EXPECTED_CONFIG = {**COMMON, **config}
    base.TENSORS_PER_LAYER = tensors_per_layer
    base.PRECISION = args.precision
    try:
        base.convert(args.input_dir, args.output, args.chunk_mib * 1024 * 1024)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Conversion failed: {error}") from error
    print(f"Export completed: {args.output}")


if __name__ == "__main__":
    main()
