#!/usr/bin/env python3
"""Export Kanana-2 30B (kanana-2-30b-a3b-instruct) BF16 Safetensors as FP16 Moirae AOT weights.

The compact tensor names are intentionally part of the engine ABI.  They keep
the 64-byte AOT table entry used by the existing mmap loader while retaining
the model's MLA and MoE topology.
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen_export"))
import q8_0  # noqa: E402

PAGE = 16384
HEADER_SIZE = 32
ENTRY_SIZE = 64
F16, Q8_0 = 1, q8_0.GGML_TYPE_Q8_0
# AOT suffixes the kernels read as FP16 only; --precision q8_0 quantizes every other tensor.
KEEP_FP16 = ("norm.weight", "kv_b.weight", "router.weight", "router.bias")
CONTRACT = {
    "architectures": ["DeepseekV3ForCausalLM"],
    "hidden_size": 2048,
    "num_hidden_layers": 48,
    "num_attention_heads": 32,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,
    "kv_lora_rank": 512,
    "q_lora_rank": None,
    "first_k_dense_replace": 1,
    "moe_layer_freq": 1,
    "n_routed_experts": 128,
    "num_experts_per_tok": 6,
    "n_shared_experts": 2,
    "n_group": 1,
    "topk_group": 1,
    "moe_intermediate_size": 768,
    "intermediate_size": 6144,
    "vocab_size": 128256,
    "max_position_embeddings": 32768,
    "bos_token_id": 128000,
    "eos_token_id": 128010,
    "rms_norm_eps": 1e-6,
    "scoring_func": "sigmoid",
    "norm_topk_prob": True,
    "topk_method": "noaux_tc",
    "routed_scaling_factor": 2.448,
    "rope_theta": 1000000,
    "rope_interleave": True,
    "rope_scaling": None,
    "hidden_act": "silu",
    "attention_bias": False,
    "tie_word_embeddings": False,
}
LAYERS, EXPERTS = 48, 128


def align(value):
    return (value + PAGE - 1) & -PAGE


def target_name(name):
    globals_ = {
        "model.embed_tokens.weight": "token_embd.weight",
        "model.norm.weight": "output_norm.weight",
        "lm_head.weight": "output.weight",
    }
    if name in globals_:
        return globals_[name]
    prefix = "model.layers."
    if not name.startswith(prefix):
        raise ValueError(f"unsupported tensor {name}")
    parts = name[len(prefix):].split(".")
    if len(parts) < 3 or not parts[0].isdigit():
        raise ValueError(f"invalid layer tensor {name}")
    layer, suffix = parts[0], ".".join(parts[1:])
    direct = {
        "input_layernorm.weight": "attn_norm.weight",
        "post_attention_layernorm.weight": "ffn_norm.weight",
        "self_attn.q_proj.weight": "attn.q.weight",
        "self_attn.kv_a_proj_with_mqa.weight": "attn.kv_a.weight",
        "self_attn.kv_a_layernorm.weight": "attn.kv_norm.weight",
        "self_attn.kv_b_proj.weight": "attn.kv_b.weight",
        "self_attn.o_proj.weight": "attn.o.weight",
        "mlp.gate.weight": "moe.router.weight",
        "mlp.gate.e_score_correction_bias": "moe.router.bias",
        "mlp.gate_proj.weight": "mlp.gate.weight",
        "mlp.up_proj.weight": "mlp.up.weight",
        "mlp.down_proj.weight": "mlp.down.weight",
        "mlp.shared_experts.gate_proj.weight": "moe.shared.gate.weight",
        "mlp.shared_experts.up_proj.weight": "moe.shared.up.weight",
        "mlp.shared_experts.down_proj.weight": "moe.shared.down.weight",
    }
    if suffix in direct:
        return f"blk.{layer}.{direct[suffix]}"
    # model.layers.1.mlp.experts.63.down_proj.weight
    expert = "mlp.experts."
    if suffix.startswith(expert):
        expert_parts = suffix[len(expert):].split(".")
        if len(expert_parts) != 3 or not expert_parts[0].isdigit():
            raise ValueError(f"invalid expert tensor {name}")
        projection = {"gate_proj.weight": "gate", "up_proj.weight": "up",
                      "down_proj.weight": "down"}.get(".".join(expert_parts[1:]))
        if projection:
            return f"blk.{layer}.moe.e{expert_parts[0]}.{projection}.weight"
    raise ValueError(f"unsupported tensor {name}")


def expected_targets():
    names = {"token_embd.weight", "output_norm.weight", "output.weight"}
    attention = ("attn_norm.weight", "ffn_norm.weight", "attn.q.weight",
                 "attn.kv_a.weight", "attn.kv_norm.weight",
                 "attn.kv_b.weight", "attn.o.weight")
    for layer in range(LAYERS):
        names.update(f"blk.{layer}.{item}" for item in attention)
        if layer == 0:
            names.update(f"blk.0.mlp.{item}.weight" for item in ("gate", "up", "down"))
            continue
        names.add(f"blk.{layer}.moe.router.weight")
        names.add(f"blk.{layer}.moe.router.bias")
        for shared in ("gate", "up", "down"):
            names.add(f"blk.{layer}.moe.shared.{shared}.weight")
        for expert in range(EXPERTS):
            for projection in ("gate", "up", "down"):
                names.add(f"blk.{layer}.moe.e{expert}.{projection}.weight")
    return names


def expected_shape(name):
    if name in ("model.embed_tokens.weight", "lm_head.weight"):
        return [128256, 2048]
    if name == "model.norm.weight" or name.endswith("layernorm.weight"):
        return [2048] if not name.endswith("kv_a_layernorm.weight") else [512]
    if ".self_attn.q_proj.weight" in name:
        return [6144, 2048]
    if ".self_attn.kv_a_proj_with_mqa.weight" in name:
        return [576, 2048]
    if ".self_attn.kv_b_proj.weight" in name:
        return [8192, 512]
    if ".self_attn.o_proj.weight" in name:
        return [2048, 4096]
    if name.endswith(".mlp.gate.e_score_correction_bias"):
        return [128]
    if name.endswith(".mlp.gate.weight"):
        return [128, 2048]
    if ".mlp.shared_experts." in name:
        return [1536, 2048] if "down_proj" not in name else [2048, 1536]
    if ".mlp.experts." in name:
        return [768, 2048] if "down_proj" not in name else [2048, 768]
    if ".mlp." in name:
        return [6144, 2048] if "down_proj" not in name else [2048, 6144]
    raise ValueError(f"no shape contract for {name}")


def json_file(path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error


def validate_config(config):
    for key, expected in CONTRACT.items():
        if key not in config or config[key] != expected:
            raise ValueError(f"unsupported config: {key}={config.get(key)!r}, expected {expected!r}")


def shard_header(path):
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"short Safetensors header in {path}")
        length = struct.unpack("<Q", raw)[0]
        if length == 0 or length > path.stat().st_size - 8:
            raise ValueError(f"invalid Safetensors header length in {path}")
        try:
            header = json.loads(f.read(length))
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid Safetensors JSON in {path}") from error
    return 8 + length, header


def layout(input_dir, precision="fp16"):
    index = json_file(input_dir / "model.safetensors.index.json")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise ValueError("missing Safetensors weight_map")
    headers, entries = {}, []
    for source_name, shard_name in weight_map.items():
        if not isinstance(source_name, str) or not isinstance(shard_name, str):
            raise ValueError("non-string Safetensors index entry")
        if shard_name not in headers:
            path = input_dir / shard_name
            if not path.is_file():
                raise ValueError(f"missing indexed shard {path}")
            headers[shard_name] = (path, *shard_header(path))
        path, data_start, header = headers[shard_name]
        tensor = header.get(source_name)
        if not isinstance(tensor, dict) or tensor.get("dtype") != "BF16":
            raise ValueError(f"{source_name} is not BF16")
        offsets, shape = tensor.get("data_offsets"), tensor.get("shape")
        if (not isinstance(offsets, list) or len(offsets) != 2 or
                not all(isinstance(v, int) for v in offsets) or
                not isinstance(shape, list) or not all(isinstance(v, int) and v > 0 for v in shape)):
            raise ValueError(f"invalid metadata for {source_name}")
        elements = int(np.prod(shape))
        if shape != expected_shape(source_name):
            raise ValueError(f"shape contract mismatch for {source_name}: {shape}")
        if offsets[1] - offsets[0] != elements * 2:
            raise ValueError(f"invalid BF16 payload size for {source_name}")
        entries.append({"source": source_name, "target": target_name(source_name),
                        "path": path, "data_start": data_start, "offset": offsets[0],
                        "source_size": elements * 2})
        entry = entries[-1]
        quantized = precision != "fp16" and not entry["target"].endswith(KEEP_FP16)
        entry["type"] = Q8_0 if quantized and precision == "q8_0" else F16
        # q8_0-as-fp16 writes the Q8_0 values back as FP16, a reference for the Q8_0 kernels.
        entry["requantized"] = quantized and precision == "q8_0-as-fp16"
        entry["size"] = q8_0.quantized_bytes(elements) if entry["type"] == Q8_0 else elements * 2
    targets = {entry["target"] for entry in entries}
    if len(targets) != len(entries) or targets != expected_targets():
        missing, extra = expected_targets() - targets, targets - expected_targets()
        raise ValueError(f"checkpoint tensor contract mismatch (missing={len(missing)}, extra={len(extra)})")
    return sorted(entries, key=lambda entry: entry["target"])


def write_tensor(source, destination, entry, chunk):
    source.seek(entry["data_start"] + entry["offset"])
    remaining = entry["source_size"]
    while remaining:
        raw = source.read(min(remaining, chunk))
        if not raw:
            raise ValueError(f"short payload for {entry['source']}")
        # BF16 -> FP32 -> IEEE FP16, preserving the model's selected FP16 contract.
        fp32 = (np.frombuffer(raw, dtype="<u2").astype("<u4") << 16).view("<f4")
        if entry["type"] == Q8_0:
            destination.write(q8_0.quantize(fp32).tobytes())
        elif entry["requantized"]:
            destination.write(q8_0.dequantize(q8_0.quantize(fp32)).astype("<f2").tobytes())
        else:
            destination.write(fp32.astype("<f2").tobytes())
        remaining -= len(raw)


def convert(input_dir, output, chunk_mib=64, precision="fp16"):
    validate_config(json_file(input_dir / "config.json"))
    entries = layout(input_dir, precision)
    if chunk_mib <= 0:
        raise ValueError("chunk-mib must be positive")
    offset = align(HEADER_SIZE + ENTRY_SIZE * len(entries))
    for entry in entries:
        entry["aot_offset"] = offset
        offset = align(offset + entry["size"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as out:
        out.write(struct.pack("<4sIIIQQ", b"AOTW", 1, len(entries), 0, offset, 0))
        for entry in entries:
            name = entry["target"].encode("ascii")
            if len(name) >= 40:
                raise ValueError(f"AOT name too long: {entry['target']}")
            out.write(struct.pack("<40sIIQQ", name, entry["type"], 0, entry["aot_offset"], entry["size"]))
        opened, position = {}, out.tell()
        try:
            for entry in entries:
                out.write(b"\0" * (entry["aot_offset"] - position))
                source = opened.setdefault(entry["path"], entry["path"].open("rb"))
                write_tensor(source, out, entry, chunk_mib * 1024 * 1024)
                position = out.tell()
            out.write(b"\0" * (offset - position))
        finally:
            for source in opened.values():
                source.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chunk-mib", type=int, default=64)
    parser.add_argument("--precision", choices=("fp16", "q8_0", "q8_0-as-fp16"), default="fp16",
                        help="q8_0 writes every matrix except KV-B and the router as GGML Q8_0 blocks")
    arguments = parser.parse_args()
    try:
        convert(arguments.input_dir, arguments.output, arguments.chunk_mib, arguments.precision)
    except (OSError, ValueError) as error:
        raise SystemExit(f"conversion failed: {error}") from error
    print(f"Export completed: {arguments.output}")
