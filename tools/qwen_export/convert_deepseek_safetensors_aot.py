#!/usr/bin/env python3
"""Convert DeepSeek-R1-Distill-Qwen-32B BF16 Safetensors into Moirae FP16 AOT weights."""

import argparse
import json
import struct
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError as error:
    raise SystemExit(
        "numpy is required for BF16-to-FP16 conversion; install "
        "tools/qwen_export/requirements.txt first."
    ) from error


sys.path.insert(0, str(Path(__file__).resolve().parent))  # for importers that load this file by path
import q8_0  # noqa: E402  (same directory)

PAGE_SIZE_BYTES = 16384
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
HEADER_SIZE = 32
TENSORS_PER_LAYER = 12  # 9 weights plus q/k/v biases
# How matrices are written: "fp16"; "q8_0" (GGML Q8_0 blocks); or
# "q8_0-as-fp16", the Q8_0 values written back as FP16, which lets the FP16
# backend serve as a reference for the Q8_0 backend.
PRECISIONS = ("fp16", "q8_0", "q8_0-as-fp16")
PRECISION = "fp16"
TENSOR_ENTRY_SIZE = 64
# Optional MLP width to pad to with zero neurons (zero rows in the gate and up
# projections, zero columns in the down projection), for models whose MLP width
# is not a multiple of the 256-value K-quant block. The model is unchanged.
MLP_PADDED_SIZE = None
EXPECTED_CONFIG = {
    "architectures": ["Qwen2ForCausalLM"],
    "model_type": "qwen2",
    "hidden_size": 5120,
    "intermediate_size": 27648,
    "num_hidden_layers": 64,
    "num_attention_heads": 40,
    "num_key_value_heads": 8,
    "vocab_size": 152064,
    "rope_theta": 1000000.0,
    "rms_norm_eps": 1e-5,
}


def align_offset(offset: int) -> int:
    return (offset + PAGE_SIZE_BYTES - 1) & ~(PAGE_SIZE_BYTES - 1)


def target_name(source_name: str) -> str:
    if source_name == "model.embed_tokens.weight":
        return "token_embd.weight"
    if source_name == "model.norm.weight":
        return "output_norm.weight"
    if source_name == "lm_head.weight":
        return "output.weight"

    prefixes = {
        "input_layernorm.weight": "attn_norm.weight",
        "post_attention_layernorm.weight": "ffn_norm.weight",
        "self_attn.q_proj.weight": "attn_q.weight",
        "self_attn.q_proj.bias": "attn_q.bias",
        "self_attn.k_proj.weight": "attn_k.weight",
        "self_attn.k_proj.bias": "attn_k.bias",
        "self_attn.v_proj.weight": "attn_v.weight",
        "self_attn.v_proj.bias": "attn_v.bias",
        "self_attn.o_proj.weight": "attn_output.weight",
        "mlp.gate_proj.weight": "ffn_gate.weight",
        "mlp.up_proj.weight": "ffn_up.weight",
        "mlp.down_proj.weight": "ffn_down.weight",
    }
    prefix = "model.layers."
    if not source_name.startswith(prefix):
        raise ValueError(f"Unsupported tensor name: {source_name}")
    remainder = source_name[len(prefix):]
    layer_text, separator, suffix = remainder.partition(".")
    if not separator or not layer_text.isdecimal() or suffix not in prefixes:
        raise ValueError(f"Unsupported tensor name: {source_name}")
    layer = int(layer_text)
    if not 0 <= layer < EXPECTED_CONFIG["num_hidden_layers"]:
        raise ValueError(f"Layer index out of range: {source_name}")
    return f"blk.{layer}.{prefixes[suffix]}"


def is_matrix(name: str) -> bool:
    return name == "token_embd.weight" or name == "output.weight" or name.endswith(".weight") and (
        ".attn_q." in name
        or ".attn_k." in name
        or ".attn_v." in name
        or ".attn_output." in name
        or ".ffn_gate." in name
        or ".ffn_up." in name
        or ".ffn_down." in name
    )


def load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read JSON from {path}: {error}") from error


def validate_config(config: dict) -> None:
    for key, expected in EXPECTED_CONFIG.items():
        if config.get(key) != expected:
            raise ValueError(
                f"Unsupported config value {key}: expected {expected!r}, "
                f"got {config.get(key)!r}"
            )


def read_safetensors_header(path: Path) -> dict:
    with path.open("rb") as file:
        raw_size = file.read(8)
        if len(raw_size) != 8:
            raise ValueError(f"{path} has no Safetensors header size")
        header_size = struct.unpack("<Q", raw_size)[0]
        if header_size == 0 or header_size > path.stat().st_size - 8:
            raise ValueError(f"{path} has an invalid Safetensors header size")
        try:
            header = json.loads(file.read(header_size))
        except json.JSONDecodeError as error:
            raise ValueError(f"{path} has invalid Safetensors JSON") from error
    # Some checkpoints (Granite) omit the metadata block; reject only a wrong format.
    if (header.get("__metadata__") or {}).get("format", "pt") != "pt":
        raise ValueError(f"{path} is not a PyTorch Safetensors file")
    return header


def read_layout(input_dir: Path) -> list[dict]:
    index = load_json(input_dir / "model.safetensors.index.json")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("model.safetensors.index.json has no weight_map")

    headers: dict[str, tuple[Path, dict]] = {}
    layout = []
    for source_name, shard_name in weight_map.items():
        if not isinstance(source_name, str) or not isinstance(shard_name, str):
            raise ValueError("Safetensors weight_map contains a non-string entry")
        if shard_name not in headers:
            shard_path = input_dir / shard_name
            if not shard_path.is_file():
                raise ValueError(f"Missing indexed shard: {shard_path}")
            headers[shard_name] = (shard_path, read_safetensors_header(shard_path))
        shard_path, header = headers[shard_name]
        source = header.get(source_name)
        if not isinstance(source, dict):
            raise ValueError(f"{source_name} is absent from {shard_name}")
        if source.get("dtype") != "BF16":
            raise ValueError(f"{source_name} must be BF16, got {source.get('dtype')!r}")
        offsets = source.get("data_offsets")
        shape = source.get("shape")
        if (not isinstance(offsets, list) or len(offsets) != 2 or
                not all(isinstance(value, int) for value in offsets) or
                not isinstance(shape, list) or not all(isinstance(value, int) and value > 0
                                                   for value in shape)):
            raise ValueError(f"{source_name} has invalid Safetensors metadata")
        source_size = offsets[1] - offsets[0]
        element_count = 1
        for dimension in shape:
            element_count *= dimension
        if source_size != element_count * 2:
            raise ValueError(f"{source_name} has inconsistent BF16 byte size")
        target = target_name(source_name)
        tail_pad = row_values = row_pad = 0
        if MLP_PADDED_SIZE is not None:
            hidden, mlp = EXPECTED_CONFIG["hidden_size"], EXPECTED_CONFIG["intermediate_size"]
            extra = MLP_PADDED_SIZE - mlp
            if target.endswith((".ffn_gate.weight", ".ffn_up.weight")):
                if shape != [mlp, hidden]:
                    raise ValueError(f"{source_name} has unexpected shape {shape}")
                tail_pad = extra * hidden
            elif target.endswith(".ffn_down.weight"):
                if shape != [hidden, mlp]:
                    raise ValueError(f"{source_name} has unexpected shape {shape}")
                row_values, row_pad = mlp, extra
        layout.append({
            "tail_pad": tail_pad,
            "row_values": row_values,
            "row_pad": row_pad,
            # Values written, including padding.
            "values": element_count + tail_pad + (element_count // row_values * row_pad if row_values else 0),
            "source_name": source_name,
            "target_name": target,
            "shard_path": shard_path,
            "source_offset": offsets[0],
            "source_size": source_size,
            "matrix": is_matrix(target),
        })

    targets = [entry["target_name"] for entry in layout]
    if len(targets) != len(set(targets)):
        raise ValueError("Multiple source tensors map to the same Moirae tensor")
    expected_count = 3 + EXPECTED_CONFIG["num_hidden_layers"] * TENSORS_PER_LAYER
    if len(layout) != expected_count:
        raise ValueError(f"Expected {expected_count} tensors, found {len(layout)}")
    return sorted(layout, key=lambda entry: entry["target_name"])


def header_data_start(path: Path) -> int:
    with path.open("rb") as file:
        return 8 + struct.unpack("<Q", file.read(8))[0]


def convert_values(fp32, matrix: bool):
    if not matrix:
        return fp32.astype("<f4")
    if PRECISION == "fp16":
        return fp32.astype("<f2")
    converted = q8_0.quantize(fp32)
    if PRECISION == "q8_0-as-fp16":
        converted = q8_0.dequantize(converted).astype("<f2")
    return converted


def write_converted_tensor(source, destination, entry: dict, chunk_bytes: int) -> None:
    source.seek(header_data_start(entry["shard_path"]) + entry["source_offset"])
    remaining = entry["source_size"]
    row_bytes = entry["row_values"] * 2
    if row_bytes:  # read whole rows, so that each can be padded
        chunk_bytes = max(1, chunk_bytes // row_bytes) * row_bytes
    while remaining:
        raw = source.read(min(remaining, chunk_bytes))
        if len(raw) != min(remaining, chunk_bytes):
            raise ValueError(f"Short read for {entry['source_name']}")
        bf16 = np.frombuffer(raw, dtype="<u2")
        fp32 = (bf16.astype("<u4") << 16).view("<f4")
        if row_bytes:
            fp32 = np.pad(fp32.reshape(-1, entry["row_values"]), ((0, 0), (0, entry["row_pad"]))).reshape(-1)
        destination.write(convert_values(fp32, entry["matrix"]).tobytes())
        remaining -= len(raw)
    if entry["tail_pad"]:
        destination.write(convert_values(np.zeros(entry["tail_pad"], dtype="<f4"), entry["matrix"]).tobytes())


def convert(input_dir: Path, output: Path, chunk_bytes: int) -> None:
    if chunk_bytes <= 0 or chunk_bytes % (2 * q8_0.BLOCK_VALUES):
        raise ValueError("chunk size must be a positive multiple of 64 bytes")
    validate_config(load_json(input_dir / "config.json"))
    layout = read_layout(input_dir)

    current_offset = align_offset(HEADER_SIZE + len(layout) * TENSOR_ENTRY_SIZE)
    for entry in layout:
        entry["offset"] = current_offset
        if not entry["matrix"]:
            entry["target_size"] = entry["values"] * 4
        elif PRECISION == "q8_0":
            entry["target_size"] = q8_0.quantized_bytes(entry["values"])
        else:
            entry["target_size"] = entry["values"] * 2
        current_offset = align_offset(current_offset + entry["target_size"])

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as destination:
        destination.write(struct.pack("<4sIIIQQ", b"AOTW", 1, len(layout), 0, current_offset, 0))
        for entry in layout:
            name = entry["target_name"].encode("ascii")
            if len(name) >= 40:
                raise ValueError(f"Moirae tensor name is too long: {entry['target_name']}")
            destination.write(struct.pack(
                "<40sIIQQ",
                name.ljust(40, b"\0"),
                (q8_0.GGML_TYPE_Q8_0 if PRECISION == "q8_0" else GGML_TYPE_F16) if entry["matrix"]
                else GGML_TYPE_F32,
                0,
                entry["offset"],
                entry["target_size"],
            ))

        current_position = destination.tell()
        sources = {}
        try:
            for entry in layout:
                padding = entry["offset"] - current_position
                destination.write(b"\0" * padding)
                source = sources.get(entry["shard_path"])
                if source is None:
                    source = entry["shard_path"].open("rb")
                    sources[entry["shard_path"]] = source
                write_converted_tensor(source, destination, entry, chunk_bytes)
                current_position = destination.tell()
            destination.write(b"\0" * (current_offset - current_position))
        finally:
            for source in sources.values():
                source.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert DeepSeek-R1-Distill-Qwen-32B BF16 Safetensors to Moirae FP16 AOT."
    )
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chunk-mib", type=int, default=64)
    parser.add_argument("--rms-norm-eps", type=float, default=EXPECTED_CONFIG["rms_norm_eps"],
                        help="expected config rms_norm_eps: 1e-5 for DeepSeek-R1 (default), "
                             "1e-6 for the same-shaped Qwen 2.5 32B checkpoint")
    args = parser.parse_args()
    EXPECTED_CONFIG["rms_norm_eps"] = args.rms_norm_eps
    try:
        convert(args.input_dir, args.output, args.chunk_mib * 1024 * 1024)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Conversion failed: {error}") from error
    print(f"Export completed: {args.output}")


if __name__ == "__main__":
    main()
