#!/usr/bin/env python3
"""Export a packed ternary (BitNet-style) Safetensors checkpoint as Moirae AOT weights.

Supports microsoft/bitnet-b1.58-2B-4T and tiiuae/Falcon3-10B-Instruct-1.58bit.
Ternary matrices are repacked row by row as bit masks: for every 32 columns,
one little-endian 32-bit word marking the +1 weights and one marking the -1
weights (bit j is column j of the group). The embedding and any separate
output projection are written as FP16; norm gains and per-matrix factors as
FP32. The compact tensor names are part of the engine ABI (see
engines/bitnet/backend/bitnet_weights.c).
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np

PAGE = 16384
HEADER_SIZE = 32
ENTRY_SIZE = 64
F32, F16, TERNARY = 0, 1, 100
# Per model: the config values the engine depends on, and how the reference
# applies the stored per-matrix scale. BitNet's AutoBitLinear multiplies the
# integer product by it; the older BitLinear used by Falcon3 divides by it.
# The AOT file always stores the multiplier.
MODELS = {
    "bitnet-2b": {
        "contract": {
            "architectures": ["BitNetForCausalLM"],
            "hidden_size": 2560, "intermediate_size": 6912, "num_hidden_layers": 30,
            "num_attention_heads": 20, "num_key_value_heads": 5,
            "hidden_act": "relu2", "rms_norm_eps": 1e-5, "rope_theta": 500000.0,
            "max_position_embeddings": 4096, "tie_word_embeddings": True, "vocab_size": 128256,
            "quantization_config": {"quant_method": "bitnet", "linear_class": "autobitlinear",
                                    "quantization_mode": "offline"},
        },
        "head_dim": 128, "sub_norms": True, "divide_by_scale": False,
    },
    "falcon3-10b": {
        "contract": {
            "architectures": ["LlamaForCausalLM"],
            "hidden_size": 3072, "intermediate_size": 23040, "num_hidden_layers": 40,
            "num_attention_heads": 12, "num_key_value_heads": 4, "head_dim": 256,
            "hidden_act": "silu", "rms_norm_eps": 1e-6, "rope_theta": 1000042,
            "max_position_embeddings": 32768, "tie_word_embeddings": False, "vocab_size": 131072,
            "attention_bias": False, "mlp_bias": False, "eos_token_id": 11,
            "quantization_config": {"modules_to_not_convert": ["lm_head"], "quant_method": "bitnet"},
        },
        "head_dim": 256, "sub_norms": False, "divide_by_scale": True,
    },
}


def expected_tensors(model):
    """Checkpoint name -> (AOT name, dtype, shape, AOT type)."""
    contract = model["contract"]
    layers, hidden, mlp = contract["num_hidden_layers"], contract["hidden_size"], contract["intermediate_size"]
    kv, vocab = contract["num_key_value_heads"] * model["head_dim"], contract["vocab_size"]
    linear = {
        "self_attn.q_proj": ("attn.q", hidden, hidden), "self_attn.k_proj": ("attn.k", kv, hidden),
        "self_attn.v_proj": ("attn.v", kv, hidden), "self_attn.o_proj": ("attn.o", hidden, hidden),
        "mlp.gate_proj": ("mlp.gate", mlp, hidden), "mlp.up_proj": ("mlp.up", mlp, hidden),
        "mlp.down_proj": ("mlp.down", hidden, mlp),
    }
    norms = {"input_layernorm": ("attn_norm", hidden), "post_attention_layernorm": ("ffn_norm", hidden)}
    if model["sub_norms"]:
        norms.update({"self_attn.attn_sub_norm": ("attn_sub_norm", hidden), "mlp.ffn_sub_norm": ("ffn_sub_norm", mlp)})
    tensors = {
        "model.embed_tokens.weight": ("token_embd.weight", "BF16", [vocab, hidden], F16),
        "model.norm.weight": ("output_norm.weight", "BF16", [hidden], F32),
    }
    if not contract["tie_word_embeddings"]:
        tensors["lm_head.weight"] = ("output.weight", "BF16", [vocab, hidden], F16)
    for layer in range(layers):
        prefix, target = f"model.layers.{layer}.", f"blk.{layer}."
        for module, (name, size) in norms.items():
            tensors[f"{prefix}{module}.weight"] = (f"{target}{name}.weight", "BF16", [size], F32)
        for module, (name, rows, cols) in linear.items():
            # Packed with four output rows per byte.
            tensors[f"{prefix}{module}.weight"] = (f"{target}{name}.weight", "U8", [rows // 4, cols], TERNARY)
            tensors[f"{prefix}{module}.weight_scale"] = (f"{target}{name}.scale", "BF16", [1], F32)
    return tensors


def unpack_ternary(packed):
    """Checkpoint layout -> [rows, cols] values in {-1, 0, +1}.

    Byte [i][j] holds, two bits at a time from the lowest bits, the weights of
    rows i, i + n, i + 2n and i + 3n at column j (n = packed rows), each stored
    as value + 1.
    """
    codes = np.concatenate([(packed >> (2 * k)) & 3 for k in range(4)], axis=0)
    if codes.max() > 2:
        raise ValueError("packed ternary tensor contains the unused code 3")
    return codes.astype(np.int8) - 1


def pack_rows(ternary):
    """[rows, cols] ternary values -> [rows, cols / 32, 2] little-endian (+1 mask, -1 mask) words."""
    rows, cols = ternary.shape
    if cols % 32:
        raise ValueError("ternary matrix width must be a multiple of 32")

    def masks(selected):
        return np.packbits(selected, axis=1, bitorder="little").view("<u4")

    return np.stack([masks(ternary > 0), masks(ternary < 0)], axis=2)


def bf16(raw):
    return (np.frombuffer(raw, dtype="<u2").astype("<u4") << 16).view("<f4")


def align(value):
    return (value + PAGE - 1) & -PAGE


def convert(input_dir, output, model):
    config = json.loads((input_dir / "config.json").read_text())
    for key, expected in model["contract"].items():
        if key not in config or config[key] != expected:
            raise ValueError(f"unsupported config: {key}={config.get(key)!r}, expected {expected!r}")
    path = input_dir / "model.safetensors"
    with path.open("rb") as source:
        header_size = struct.unpack("<Q", source.read(8))[0]
        header = json.loads(source.read(header_size))
        header.pop("__metadata__", None)
        expected = expected_tensors(model)
        if set(header) != set(expected):
            missing, extra = set(expected) - set(header), set(header) - set(expected)
            raise ValueError(f"checkpoint tensor contract mismatch (missing={sorted(missing)[:3]}, "
                             f"extra={sorted(extra)[:3]})")
        entries = []
        for name, (target, dtype, shape, kind) in expected.items():
            tensor = header[name]
            if tensor["dtype"] != dtype or tensor["shape"] != shape:
                raise ValueError(f"contract mismatch for {name}: {tensor['dtype']} {tensor['shape']}")
            start, end = tensor["data_offsets"]
            source.seek(8 + header_size + start)
            raw = source.read(end - start)
            if kind == TERNARY:
                payload = pack_rows(unpack_ternary(np.frombuffer(raw, dtype=np.uint8).reshape(shape))).tobytes()
            elif target.endswith(".scale"):
                scale = float(bf16(raw)[0])
                if not scale > 0:
                    raise ValueError(f"non-positive scale in {name}")
                payload = np.array([1.0 / scale if model["divide_by_scale"] else scale], dtype="<f4").tobytes()
            else:
                payload = bf16(raw).astype("<f2" if kind == F16 else "<f4").tobytes()
            entries.append({"target": target, "type": kind, "payload": payload})
    entries.sort(key=lambda entry: entry["target"])
    offset = align(HEADER_SIZE + ENTRY_SIZE * len(entries))
    for entry in entries:
        entry["offset"] = offset
        offset = align(offset + len(entry["payload"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as out:
        out.write(struct.pack("<4sIIIQQ", b"AOTW", 1, len(entries), 0, offset, 0))
        for entry in entries:
            name = entry["target"].encode("ascii")
            if len(name) >= 40:
                raise ValueError(f"AOT name too long: {entry['target']}")
            out.write(struct.pack("<40sIIQQ", name, entry["type"], 0, entry["offset"], len(entry["payload"])))
        for entry in entries:
            out.write(b"\0" * (entry["offset"] - out.tell()))
            out.write(entry["payload"])
        out.write(b"\0" * (offset - out.tell()))
    return len(entries), offset


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        count, size = convert(args.input_dir, args.output, MODELS[args.model])
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"Conversion failed: {error}") from error
    print(f"Export completed: {args.output} ({count} tensors, {size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
