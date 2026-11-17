#!/usr/bin/env python3
"""Export Granite 4.0 H Small, Mamba-Codestral-7B or Zamba2-7B BF16 Safetensors as Moirae AOT weights.

Matrices and norm gains are written as FP16. With --precision q8_0 the
embedding and the projection, attention and MLP matrices are written as GGML
Q8_0 blocks instead; norm gains and the small expert router stay FP16. The Mamba convolution and the
per-head Mamba vectors (A_log, D, dt_bias) are written as FP32, which is how
the engine's state-space kernels read them. The compact tensor names are part
of the engine ABI (see engines/granite-4.0-h-small/backend/granite_h_weights.c).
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
F32, F16, Q8_0 = 0, 1, q8_0.GGML_TYPE_Q8_0
# AOT suffixes kept in FP16 when quantizing.
KEEP_FP16 = ("norm.weight", "moe.router.weight")
LAYERS = 40
LAYER_TYPES = ["attention" if layer % 10 == 5 else "mamba" for layer in range(LAYERS)]
CONTRACT = {
    "architectures": ["GraniteMoeHybridForCausalLM"],
    "hidden_size": 4096,
    "num_hidden_layers": LAYERS,
    "layer_types": LAYER_TYPES,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "attention_bias": False,
    "attention_multiplier": 0.0078125,
    "position_embedding_type": "nope",
    "num_local_experts": 72,
    "num_experts_per_tok": 10,
    "intermediate_size": 768,
    "shared_intermediate_size": 1536,
    "mamba_expand": 2,
    "mamba_n_heads": 128,
    "mamba_d_head": 64,
    "mamba_d_state": 128,
    "mamba_d_conv": 4,
    "mamba_n_groups": 1,
    "mamba_conv_bias": True,
    "mamba_proj_bias": False,
    "normalization_function": "rmsnorm",
    "hidden_act": "silu",
    "rms_norm_eps": 1e-5,
    "embedding_multiplier": 12,
    "residual_multiplier": 0.22,
    "logits_scaling": 16,
    "tie_word_embeddings": True,
    "vocab_size": 100352,
    "max_position_embeddings": 131072,
    "eos_token_id": 100257,
}

# Checkpoint suffix -> (AOT suffix, shape, element type).
COMMON = {
    "input_layernorm.weight": ("attn_norm.weight", [4096], F16),
    "post_attention_layernorm.weight": ("ffn_norm.weight", [4096], F16),
    "block_sparse_moe.router.layer.weight": ("moe.router.weight", [72, 4096], F16),
    "block_sparse_moe.input_linear.weight": ("moe.in.weight", [72, 1536, 4096], F16),
    "block_sparse_moe.output_linear.weight": ("moe.out.weight", [72, 4096, 768], F16),
    "shared_mlp.input_linear.weight": ("shared.in.weight", [3072, 4096], F16),
    "shared_mlp.output_linear.weight": ("shared.out.weight", [4096, 1536], F16),
}
ATTENTION = {
    "self_attn.q_proj.weight": ("attn.q.weight", [4096, 4096], F16),
    "self_attn.k_proj.weight": ("attn.k.weight", [1024, 4096], F16),
    "self_attn.v_proj.weight": ("attn.v.weight", [1024, 4096], F16),
    "self_attn.o_proj.weight": ("attn.o.weight", [4096, 4096], F16),
}
MAMBA = {
    "mamba.in_proj.weight": ("mamba.in.weight", [16768, 4096], F16),
    "mamba.out_proj.weight": ("mamba.out.weight", [4096, 8192], F16),
    "mamba.norm.weight": ("mamba.norm.weight", [8192], F16),
    "mamba.conv1d.weight": ("mamba.conv.weight", [8448, 1, 4], F32),
    "mamba.conv1d.bias": ("mamba.conv.bias", [8448], F32),
    "mamba.A_log": ("mamba.a_log", [128], F32),
    "mamba.D": ("mamba.d", [128], F32),
    "mamba.dt_bias": ("mamba.dt_bias", [128], F32),
}
GLOBAL = {
    "model.embed_tokens.weight": ("token_embd.weight", [100352, 4096], F16),
    "model.norm.weight": ("output_norm.weight", [4096], F16),
}


def granite_tensors():
    """Checkpoint name -> (AOT name, shape, type) for the whole model."""
    tensors = dict(GLOBAL)
    for layer, kind in enumerate(LAYER_TYPES):
        for suffix, (target, shape, kind_type) in {**COMMON, **(ATTENTION if kind == "attention" else MAMBA)}.items():
            tensors[f"model.layers.{layer}.{suffix}"] = (f"blk.{layer}.{target}", shape, kind_type)
    return tensors


# mistralai/Mamba-Codestral-7B-v0.1: 64 Mamba2 layers with 8 groups, and a separate output projection.
CODESTRAL_CONTRACT = {
    "architectures": ["Mamba2ForCausalLM"],
    "hidden_size": 4096,
    "num_hidden_layers": 64,
    "expand": 2,
    "num_heads": 128,
    "head_dim": 64,
    "state_size": 128,
    "conv_kernel": 4,
    "n_groups": 8,
    "use_bias": False,
    "use_conv_bias": True,
    "rms_norm": True,
    "hidden_act": "silu",
    "layer_norm_epsilon": 1e-5,
    "time_step_limit": [0.0, float("inf")],
    "tie_word_embeddings": False,
    "vocab_size": 32768,
}


def codestral_tensors():
    tensors = {
        "backbone.embeddings.weight": ("token_embd.weight", [32768, 4096], F16),
        "backbone.norm_f.weight": ("output_norm.weight", [4096], F16),
        "lm_head.weight": ("output.weight", [32768, 4096], F16),
    }
    mixer = {
        "norm.weight": ("attn_norm.weight", [4096], F16),
        "mixer.in_proj.weight": ("mamba.in.weight", [18560, 4096], F16),
        "mixer.out_proj.weight": ("mamba.out.weight", [4096, 8192], F16),
        "mixer.norm.weight": ("mamba.norm.weight", [8192], F16),
        "mixer.conv1d.weight": ("mamba.conv.weight", [10240, 1, 4], F32),
        "mixer.conv1d.bias": ("mamba.conv.bias", [10240], F32),
        "mixer.A_log": ("mamba.a_log", [128], F32),
        "mixer.D": ("mamba.d", [128], F32),
        "mixer.dt_bias": ("mamba.dt_bias", [128], F32),
    }
    for layer in range(64):
        for suffix, (target, shape, kind) in mixer.items():
            tensors[f"backbone.layers.{layer}.{suffix}"] = (f"blk.{layer}.{target}", shape, kind)
    return tensors


# Zyphra/Zamba2-7B-Instruct: 81 Mamba2 layers; 13 of them ("hybrid") are preceded by one of two
# shared transformer blocks, whose weights the checkpoint stores at layers 6 and 11.
ZAMBA2_HYBRID = [6, 11, 17, 23, 29, 35, 41, 47, 53, 59, 65, 71, 77]
ZAMBA2_CONTRACT = {
    "architectures": ["Zamba2ForCausalLM"],
    "hidden_size": 3584,
    "num_hidden_layers": 81,
    "hybrid_layer_ids": ZAMBA2_HYBRID,
    "num_mem_blocks": 2,
    "attention_hidden_size": 7168,
    "attention_head_dim": 224,
    "num_attention_heads": 32,
    "num_key_value_heads": 32,
    "use_mem_rope": True,
    "rope_theta": 10000,
    "use_shared_attention_adapter": False,
    "use_shared_mlp_adapter": True,
    "adapter_rank": 128,
    "intermediate_size": 14336,
    "hidden_act": "gelu",
    "add_bias_linear": False,
    "mamba_expand": 2,
    "n_mamba_heads": 112,
    "mamba_headdim": 64,
    "mamba_d_state": 64,
    "mamba_d_conv": 4,
    "mamba_ngroups": 2,
    "use_conv_bias": True,
    "time_step_min": 0.001,
    "rms_norm_eps": 1e-5,
    "max_position_embeddings": 4096,
    "use_long_context": False,
    "vocab_size": 32000,
    "eos_token_id": 2,
}


def zamba2_tensors():
    tensors = {
        "model.embed_tokens.weight": ("token_embd.weight", [32000, 3584], F16),
        "model.final_layernorm.weight": ("output_norm.weight", [3584], F16),
    }
    mixer = {
        "input_layernorm.weight": ("attn_norm.weight", [3584], F16),
        "mamba.in_proj.weight": ("mamba.in.weight", [14704, 3584], F16),
        "mamba.out_proj.weight": ("mamba.out.weight", [3584, 7168], F16),
        "mamba.norm.weight": ("mamba.norm.weight", [7168], F16),
        "mamba.conv1d.weight": ("mamba.conv.weight", [7424, 1, 4], F32),
        "mamba.conv1d.bias": ("mamba.conv.bias", [7424], F32),
        "mamba.A_log": ("mamba.a_log", [112], F32),
        "mamba.D": ("mamba.d", [112], F32),
        "mamba.dt_bias": ("mamba.dt_bias", [112], F32),
    }
    block = {
        "input_layernorm.weight": ("shared.norm.weight", [7168], F16),
        "pre_ff_layernorm.weight": ("shared.ffn_norm.weight", [3584], F16),
        "self_attn.q_proj.weight": ("attn.q.weight", [7168, 7168], F16),
        "self_attn.k_proj.weight": ("attn.k.weight", [7168, 7168], F16),
        "self_attn.v_proj.weight": ("attn.v.weight", [7168, 7168], F16),
        "self_attn.o_proj.weight": ("attn.o.weight", [3584, 7168], F16),
        "feed_forward.gate_up_proj.weight": ("shared.in.weight", [28672, 3584], F16),
        "feed_forward.down_proj.weight": ("shared.out.weight", [3584, 14336], F16),
    }
    for layer in range(81):
        hybrid = layer in ZAMBA2_HYBRID
        prefix = f"model.layers.{layer}." + ("mamba_decoder." if hybrid else "")
        for suffix, (target, shape, kind) in mixer.items():
            tensors[prefix + suffix] = (f"blk.{layer}.{target}", shape, kind)
        if hybrid:
            tensors[f"model.layers.{layer}.linear.weight"] = (f"blk.{layer}.linear.weight", [3584, 3584], F16)
    for block_id, holder in enumerate(ZAMBA2_HYBRID[:2]):
        base = f"model.layers.{holder}.shared_transformer."
        for suffix, (target, shape, kind) in block.items():
            tensors[base + suffix] = (f"blk.{holder}.{target}", shape, kind)
        # Each use of the block has its own adapter, named in the engine after the layer that uses it.
        for slot in range(block_id, len(ZAMBA2_HYBRID), 2):
            adapter = f"{base}feed_forward.gate_up_proj_adapter_list.{slot}."
            layer = ZAMBA2_HYBRID[slot]
            tensors[adapter + "0.weight"] = (f"blk.{layer}.adapter.a.weight", [128, 3584], F16)
            tensors[adapter + "1.weight"] = (f"blk.{layer}.adapter.b.weight", [28672, 128], F16)
    return tensors


# Model -> (config contract, tensor table); the tables must agree with include/granite_h_config.h.
MODELS = {
    "granite-h-small": (CONTRACT, granite_tensors),
    "codestral-mamba": (CODESTRAL_CONTRACT, codestral_tensors),
    "zamba2-7b": (ZAMBA2_CONTRACT, zamba2_tensors),
}


def align(value):
    return (value + PAGE - 1) & -PAGE


def json_file(path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error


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


def layout(input_dir, precision="fp16", model="granite-h-small"):
    weight_map = json_file(input_dir / "model.safetensors.index.json").get("weight_map")
    if not isinstance(weight_map, dict):
        raise ValueError("missing Safetensors weight_map")
    expected = MODELS[model][1]()
    if set(weight_map) != set(expected):
        missing, extra = set(expected) - set(weight_map), set(weight_map) - set(expected)
        raise ValueError(f"checkpoint tensor contract mismatch (missing={sorted(missing)[:3]}, "
                         f"extra={sorted(extra)[:3]})")
    headers, entries = {}, []
    for source_name, shard_name in weight_map.items():
        if shard_name not in headers:
            path = input_dir / shard_name
            if not path.is_file():
                raise ValueError(f"missing indexed shard {path}")
            headers[shard_name] = (path, *shard_header(path))
        path, data_start, header = headers[shard_name]
        tensor = header.get(source_name)
        if not isinstance(tensor, dict) or tensor.get("dtype") != "BF16":
            raise ValueError(f"{source_name} is not BF16")
        target, shape, kind = expected[source_name]
        offsets = tensor.get("data_offsets")
        if tensor.get("shape") != shape:
            raise ValueError(f"shape contract mismatch for {source_name}: {tensor.get('shape')}")
        elements = int(np.prod(shape))
        if (not isinstance(offsets, list) or len(offsets) != 2 or offsets[1] - offsets[0] != elements * 2):
            raise ValueError(f"invalid BF16 payload for {source_name}")
        quantized = kind == F16 and precision != "fp16" and not target.endswith(KEEP_FP16)
        if quantized and precision == "q8_0":
            kind = Q8_0
        size = q8_0.quantized_bytes(elements) if kind == Q8_0 else elements * (2 if kind == F16 else 4)
        entries.append({"source": source_name, "target": target, "path": path, "data_start": data_start,
                        "offset": offsets[0], "elements": elements, "type": kind, "size": size,
                        "requantized": quantized and precision == "q8_0-as-fp16"})
    return sorted(entries, key=lambda entry: entry["target"])


def write_tensor(source, destination, entry, chunk):
    source.seek(entry["data_start"] + entry["offset"])
    remaining = entry["elements"] * 2
    while remaining:
        raw = source.read(min(remaining, chunk))
        if not raw:
            raise ValueError(f"short payload for {entry['source']}")
        fp32 = (np.frombuffer(raw, dtype="<u2").astype("<u4") << 16).view("<f4")
        if entry["type"] == Q8_0:
            destination.write(q8_0.quantize(fp32).tobytes())
        elif entry["requantized"]:
            destination.write(q8_0.dequantize(q8_0.quantize(fp32)).astype("<f2").tobytes())
        else:
            destination.write(fp32.astype("<f2" if entry["type"] == F16 else "<f4").tobytes())
        remaining -= len(raw)


def convert(input_dir, output, chunk_mib=64, precision="fp16", model="granite-h-small"):
    config = json_file(input_dir / "config.json")
    for key, expected in MODELS[model][0].items():
        if key not in config or config[key] != expected:
            raise ValueError(f"unsupported config: {key}={config.get(key)!r}, expected {expected!r}")
    entries = layout(input_dir, precision, model)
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
                source = opened.get(entry["path"])
                if source is None:
                    source = opened[entry["path"]] = entry["path"].open("rb")
                write_tensor(source, out, entry, chunk_mib * 1024 * 1024)
                position = out.tell()
            out.write(b"\0" * (offset - position))
        finally:
            for source in opened.values():
                source.close()
    return len(entries), offset


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chunk-mib", type=int, default=64)
    parser.add_argument("--model", choices=sorted(MODELS), default="granite-h-small")
    parser.add_argument("--precision", choices=("fp16", "q8_0", "q8_0-as-fp16"), default="fp16",
                        help="q8_0-as-fp16 writes the Q8_0 values back as FP16, a reference for the Q8_0 kernels")
    args = parser.parse_args()
    try:
        count, size = convert(args.input_dir, args.output, args.chunk_mib, args.precision, args.model)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Conversion failed: {error}") from error
    print(f"Export completed: {args.output} ({count} tensors, {size / 1e9:.1f} GB)")


if __name__ == "__main__":
    main()
