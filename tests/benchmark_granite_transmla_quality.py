#!/usr/bin/env python3
"""Compare improved CARE-E and GQA on the Granite 8B oracle reference prefixes.

Runs in PyTorch on MPS. This measures next-token agreement with a known prefix,
not free-running generation. Use the same text (16 x 256 tokens) as the exports.
"""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import struct
import sys

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, DynamicCache
from transformers.models.granite.modeling_granite import apply_rotary_pos_emb

from benchmark_granite_transmla import MODEL, MOIRAE, PROFILES, ROOT, TOKENIZER

sys.path.insert(0, str(ROOT.parent))
from ananke.tools.granite_export import convert_transmla_safetensors_aot as export

ORACLES = MOIRAE / "bin/granite-4.2/8b/oracles"


def scales(model, calibration):
    chunks = export.calibration_chunks(calibration, TOKENIZER, 16, 256)
    with redirect_stdout(sys.stderr):
        _, keys, values = export.capture_activations(model, chunks, "mps", 0)
    result = []
    for key, value in zip(keys, values):
        k = export.flatten_activations(key).reshape(-1, 8, 2, 64)
        v = export.flatten_activations(value).reshape(-1, 8, 128)
        # The radius bounds both members of each pair at all RoPE positions.
        maxima = (k.norm(dim=2).amax(0).repeat(1, 2), v.abs().amax(0))
        tables = [(x[:, None, :] / 127).half() for x in maxima]
        if any(not table.isfinite().all() or (table <= 0).any() for table in tables):
            raise ValueError("Invalid INT8 GQA calibration range")
        result.append([table.to("mps") for table in tables])
    return result


class Int8GQA(DynamicCache):
    def __init__(self, model, tables):
        super().__init__(config=model.config)
        self.tables = tables

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        sk, sv = self.tables[layer_idx]

        def pack(x, scale):
            return (x.float() / scale.float()).round().clamp(-127, 127).to(torch.int8)

        keys, values = super().update(
            pack(key_states, sk), pack(value_states, sv), layer_idx, cache_kwargs
        )
        return keys.half() * sk, values.half() * sv


def read_aot(path):
    with path.open("rb") as f:
        magic, version, count, _, total, _ = struct.unpack("<4sIIIQQ", f.read(32))
        if magic != b"AOTW" or version != 1 or count != 403 or total != path.stat().st_size:
            raise ValueError(f"Not a Granite CARE AOT: {path}")
        entries = [struct.unpack("<40sIIQQ", f.read(64)) for _ in range(count)]
    info = {n.rstrip(b"\0").decode(): (start, size) for n, kind, _, start, size
            in entries if kind == export.GGML_F16}

    def load(name, rows):
        start, size = info[name]
        if size % (rows * 2) or start + size > total:
            raise ValueError(f"Invalid {name} shape or extent in {path}")
        array = np.memmap(path, mode="r", offset=start, dtype="<f2", shape=(size // 2,))
        return torch.from_numpy(array.reshape(rows, -1).copy()).to("mps")

    return load


def split_half(z):
    return z.unflatten(-1, (64, 2)).transpose(-1, -2).flatten(-2)


def int4_round_trip(latents):
    # Group before the split: adaptive ranks need not be multiples of four.
    x = latents.unflatten(-1, (-1, 4))
    hi, lo = x.amax(-1, keepdim=True), x.amin(-1, keepdim=True)
    scale = torch.where(hi > -lo, -hi, -lo) / 8
    normalized = x.float() / torch.where(scale == 0, 1, scale).float()
    codes = (normalized + 0.5).floor().clamp(-8, 7)
    return (codes.half() * scale).flatten(-2), x.numel() // 2 + scale.nbytes


class CARE(torch.nn.Module):
    def __init__(self, original, load, bits):
        super().__init__()
        prefix = f"blk.{original.layer_idx}.attn_"
        self.q = load(prefix + "q.weight", 8192)
        self.a = load(prefix + "kv_a.weight", 1024 if bits == 16 else 1920)
        self.bk = load(prefix + "kv_b_k.weight", 4096)
        self.bv = load(prefix + "kv_b_v.weight", 4096)
        self.o = original.o_proj
        self.scale = original.scaling
        self.bits = bits

    def forward(self, hidden_states, position_embeddings, attention_mask, **_):
        x = hidden_states
        n = x.shape[1]
        q = F.linear(x, self.q).view(1, n, 32, 256).transpose(1, 2)
        a = F.linear(x, self.a)
        latents, kr = a.split((self.bk.shape[1] + self.bv.shape[1], 128), -1)
        if self.bits == 4:
            latents, cache_bytes = int4_round_trip(latents)
        else:
            if self.bits == 8:
                latents = latents.round().clamp(-127, 127).to(torch.int8)
            cache_bytes = latents.nbytes
        if cache_bytes + kr.nbytes != n * 2048:
            raise ValueError("Incorrect logical KV payload")
        k, v = latents.split((self.bk.shape[1], self.bv.shape[1]), -1)
        q, qr = q.chunk(2, -1)
        qr, kr = apply_rotary_pos_emb(split_half(qr), split_half(kr[:, None]), *position_embeddings)
        key = F.linear(k.half(), self.bk).view(1, n, 32, 128).transpose(1, 2)
        value = F.linear(v.half(), self.bv).view(1, n, 32, 128).transpose(1, 2)
        q = torch.cat((q, qr), -1)
        key = torch.cat((key, kr.expand(-1, 32, -1, -1)), -1)
        scores = (q @ key.mT) * self.scale
        if attention_mask is None:
            raise RuntimeError("Expected an explicit causal mask")
        prob = (scores + attention_mask).softmax(dim=-1, dtype=torch.float32).half()
        return self.o((prob @ value).transpose(1, 2).reshape_as(x)), None


def score(model, tables=None):
    out = {}
    for path in sorted(ORACLES.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            prompt = data["prompt_ids"].tolist()
            ref = data["generated_ids"].tolist()
        ids = torch.tensor([prompt + ref[:-1]], device="mps")
        cache = Int8GQA(model, tables) if tables else None
        logits = model(input_ids=ids, past_key_values=cache, use_cache=cache is not None,
                       logits_to_keep=len(ref)).logits[0].cpu().float()
        if not logits.isfinite().all():
            raise ValueError(f"Nonfinite logits for {path.stem}")
        matches = (logits.argmax(-1) == torch.tensor(ref)).tolist()
        out[path.stem] = dict(matches=sum(matches), total=len(ref),
                              prefix=matches.index(False) if False in matches else len(ref))
    if not out:
        raise FileNotFoundError(ORACLES)
    return dict(matches=sum(x["matches"] for x in out.values()),
                total=sum(x["total"] for x in out.values()), cases=out)


@torch.inference_mode()
def run(args):
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False, dtype=torch.float16,
        attn_implementation="eager").eval().to("mps")
    original = [layer.self_attn for layer in model.model.layers]
    result = {"gqa": score(model)}
    if result["gqa"]["matches"] != result["gqa"]["total"]:
        raise RuntimeError(f"Reference control failed: {result}")
    result["gqa-int8"] = score(model, scales(model, args.calibration_file))
    for label, path, bits in (
        ("care-e-fp16", args.fp16, 16),
        ("care-e-int8", args.int8, 8),
        ("care-e-int4", args.int8, 4),
    ):
        load = read_aot(path)
        for layer, attention in zip(model.model.layers, original):
            layer.self_attn = CARE(attention, load, bits)
        result[label] = score(model.eval())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp16", type=Path, default=PROFILES["care-e-fp16"][1])
    parser.add_argument("--int8", type=Path, default=PROFILES["care-e-int8"][1],
                        help="normalized FP16 weights shared by the INT8 and INT4 caches")
    parser.add_argument("--calibration-file", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args)), flush=True)
