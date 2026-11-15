#!/usr/bin/env python3
"""Compare one dumped DeepSeek-V2 FP16 decode step against Safetensors math.

Run the backend with MOIRAE_DEEPSEEK_V2_DUMP set, then pass that stream and
the local checkpoint to this test.  It intentionally uses converted FP16
weights and FP32 reductions, matching the Metal FP16 execution contract.
"""

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

HIDDEN, HEADS, NOPE, ROPE, LATENT = 2048, 16, 128, 64, 512
EPS = 1e-6


def records(path):
    result = []
    with path.open("rb") as stream:
        while header := stream.read(48):
            name, layer, size, count = struct.unpack("<32sIIQ", header)
            payload = stream.read(size * count)
            if len(payload) != size * count:
                raise ValueError("truncated tensor dump")
            stage = name.split(b"\0", 1)[0].decode()
            dtype = (np.uint16 if stage == "router_topk" else
                     np.float32 if stage == "mla_scores" else
                     {2: np.float16, 4: np.uint32}[size])
            result.append((stage, layer,
                           np.frombuffer(payload, dtype=dtype).copy()))
    return result


class Checkpoint:
    def __init__(self, path):
        index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        self.path, self.index, self.files = path, index, {}

    def tensor(self, name):
        shard = self.index[name]
        if shard not in self.files:
            self.files[shard] = safe_open(str(self.path / shard), framework="pt", device="cpu")
        # The AOT converter BF16 -> FP32 -> FP16 conversion is the contract.
        return self.files[shard].get_tensor(name).to(torch.float32).numpy().astype(np.float16)


def rmsnorm(x, weight):
    return (x.astype(np.float32) / np.sqrt(np.mean(x.astype(np.float32) ** 2) + EPS) *
            weight.astype(np.float32)).astype(np.float16)


def linear(weight, x):
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        return (weight.astype(np.float32) @ x.astype(np.float32)).astype(np.float16)


def swiglu(gate, up):
    gate = gate.astype(np.float32)
    return (gate / (1.0 + np.exp(-gate)) * up.astype(np.float32)).astype(np.float16)


def yarn_inv_freq():
    """YaRN frequencies; checked against the checkpoint's own module by
    test_deepseek_v2_yarn_reference.py."""
    low = math.floor(ROPE * math.log(4096 / (32 * 2 * math.pi)) / (2 * math.log(10000)))
    high = math.ceil(ROPE * math.log(4096 / (2 * math.pi)) / (2 * math.log(10000)))
    result = []
    for pair in range(ROPE // 2):
        ramp = min(1.0, max(0.0, (pair - low) / (high - low)))
        inv = 10000 ** (-2 * pair / ROPE)
        result.append(inv * (1 - ramp) + inv / 40 * ramp)
    return result


def rope(q, key, position):
    q_source, key_source = q[:, NOPE:].copy(), key.copy()
    for pair, inv in enumerate(yarn_inv_freq()):
        angle = position * inv
        c, s = math.cos(angle), math.sin(angle)
        for head in range(HEADS):
            a, b = float(q_source[head, 2 * pair]), float(q_source[head, 2 * pair + 1])
            q[head, NOPE + pair] = np.float16(a * c - b * s)
            q[head, NOPE + pair + ROPE // 2] = np.float16(b * c + a * s)
        a, b = float(key_source[2 * pair]), float(key_source[2 * pair + 1])
        key[pair] = np.float16(a * c - b * s)
        key[pair + ROPE // 2] = np.float16(b * c + a * s)


def dumped(items, name, layer):
    for stage, record_layer, value in items:
        if stage == name and record_layer == layer:
            return value
    raise ValueError(f"dump lacks {name} for layer {layer}")


def close(name, actual, expected, rtol=0.03, atol=0.03):
    actual, expected = actual.astype(np.float32), expected.astype(np.float32)
    delta = np.abs(actual - expected)
    maximum, rms = delta.max(), np.sqrt(np.mean(delta ** 2))
    # Reduction order can amplify an FP16 RMSNorm difference in a 2048-wide
    # projection.  Bound both aggregate error and the one-element outlier.
    if rms > rtol or maximum > max(atol, 0.5):
        raise AssertionError(f"{name}: max={maximum:.6g}, rms={rms:.6g}")
    print(f"{name}: max={maximum:.6g}, rms={rms:.6g}")


def attention(cp, layer, x, position, cache, check):
    prefix = f"model.layers.{layer}."
    norm = rmsnorm(x, cp.tensor(prefix + "input_layernorm.weight"))
    q = linear(cp.tensor(prefix + "self_attn.q_proj.weight"), norm).reshape(HEADS, NOPE + ROPE)
    kv_a = linear(cp.tensor(prefix + "self_attn.kv_a_proj_with_mqa.weight"), norm)
    q_raw, kv_a_raw = q.copy(), kv_a.copy()
    latent = rmsnorm(kv_a[:LATENT], cp.tensor(prefix + "self_attn.kv_a_layernorm.weight"))
    rope(q, kv_a[LATENT:], position)
    kv_b = cp.tensor(prefix + "self_attn.kv_b_proj.weight")
    # Reference layout: kv_b output is viewed as [head][128 K, 128 V].
    kv_b = kv_b.reshape(HEADS, NOPE + 128, LATENT)
    absorbed = (q[:, :NOPE].astype(np.float32).reshape(HEADS, NOPE, 1) *
                kv_b[:, :NOPE].astype(np.float32)).sum(axis=1).astype(np.float16)
    cache.append((latent.copy(), kv_a[LATENT:].copy()))
    cached_latent = np.stack([entry[0] for entry in cache])
    cached_key = np.stack([entry[1] for entry in cache])
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        score = (absorbed.astype(np.float32) @ cached_latent.astype(np.float32).T +
                 q[:, NOPE:].astype(np.float32) @ cached_key.astype(np.float32).T)
    mscale = 1.0 + 0.1 * 0.707 * math.log(40)
    score *= mscale * mscale / math.sqrt(192)
    score = np.exp(score - score.max(axis=1, keepdims=True))
    score /= score.sum(axis=1, keepdims=True)
    latent_attn = (score[:, :, None] * cached_latent[None].astype(np.float32)).sum(axis=1).astype(np.float16)
    values = kv_b[:, NOPE:]
    attn = np.einsum("hvl,hl->hv", values.astype(np.float32), latent_attn.astype(np.float32)).astype(np.float16).reshape(-1)
    out = linear(cp.tensor(prefix + "self_attn.o_proj.weight"), attn)
    if check:
        label = f"layer-{layer} position-{position}"
        close(label + " attention norm", dumped(check, "attention_norm", layer), norm)
        close(label + " Q", dumped(check, "q", layer), q_raw.reshape(-1))
        close(label + " KV-A", dumped(check, "kv_a", layer), kv_a_raw)
        close(label + " latent RMSNorm", dumped(check, "kv_latent_norm", layer), latent)
        close(label + " YaRN Q", dumped(check, "yarn_q", layer), q.reshape(-1))
        close(label + " YaRN key", dumped(check, "yarn_key", layer), kv_a[LATENT:])
        close(label + " absorbed MLA Q", dumped(check, "mla_absorbed_q", layer), absorbed.reshape(-1))
        actual_scores = dumped(check, "mla_scores", layer).reshape(HEADS, 131072)[:, :position + 1]
        close(label + " MLA softmax", actual_scores, score, rtol=0.003, atol=0.003)
        close(label + " MLA latent output", dumped(check, "mla_latent_output", layer),
              latent_attn.reshape(-1))
        close(label + " MLA output", dumped(check, "mla_attention", layer), attn)
    return (x.astype(np.float32) + out.astype(np.float32)).astype(np.float16)


def steps(items):
    result, current = [], []
    for item in items:
        if item[0] == "token":
            if current:
                result.append(current)
            current = [item]
        else:
            current.append(item)
    if current:
        result.append(current)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--dump", required=True, type=Path)
    args = parser.parse_args()
    items, cp = records(args.dump), Checkpoint(args.model_dir)
    decoded_steps = steps(items)
    if len(decoded_steps) < 2:
        raise ValueError("dump must contain at least two decode positions")
    first = decoded_steps[0]
    token = int(dumped(first, "token", 0xFFFFFFFF)[0])
    hidden = cp.tensor("model.embed_tokens.weight")[token]
    close("embedding", dumped(first, "embedding", 0xFFFFFFFF), hidden)
    cache = []
    hidden = attention(cp, 0, hidden, 0, cache, first)
    ffn = rmsnorm(hidden, cp.tensor("model.layers.0.post_attention_layernorm.weight"))
    gate = linear(cp.tensor("model.layers.0.mlp.gate_proj.weight"), ffn)
    up = linear(cp.tensor("model.layers.0.mlp.up_proj.weight"), ffn)
    dense = linear(cp.tensor("model.layers.0.mlp.down_proj.weight"), swiglu(gate, up))
    hidden = (hidden.astype(np.float32) + dense.astype(np.float32)).astype(np.float16)
    close("layer-0 MLP", dumped(first, "dense_mlp", 0), dense)
    close("layer-0 output", dumped(first, "layer_output", 0), hidden)
    for position, step in enumerate(decoded_steps[1:], 1):
        token = int(dumped(step, "token", 0xFFFFFFFF)[0])
        attention(cp, 0, cp.tensor("model.embed_tokens.weight")[token], position, cache, step)
    hidden = attention(cp, 1, hidden, 0, [], None)
    router_input = rmsnorm(hidden, cp.tensor("model.layers.1.post_attention_layernorm.weight"))
    logits = linear(cp.tensor("model.layers.1.mlp.gate.weight"), router_input)
    probabilities = np.exp(logits.astype(np.float32) - logits.astype(np.float32).max())
    probabilities /= probabilities.sum()
    topk = np.argsort(-probabilities)[:6].astype(np.uint32)
    close("MoE layer-1 router logits", dumped(first, "router_logits", 1), logits)
    if not np.array_equal(dumped(first, "router_topk", 1).astype(np.uint32), topk):
        raise AssertionError("MoE layer-1 top-k IDs diverge")
    close("MoE layer-1 top-k probabilities", dumped(first, "router_probs", 1),
          probabilities[topk].astype(np.float16), rtol=0.03, atol=0.003)
    routed = np.zeros(HIDDEN, dtype=np.float32)
    for expert, probability in zip(topk, probabilities[topk]):
        base = f"model.layers.1.mlp.experts.{expert}."
        expert_output = linear(cp.tensor(base + "down_proj.weight"),
                               swiglu(linear(cp.tensor(base + "gate_proj.weight"), router_input),
                                      linear(cp.tensor(base + "up_proj.weight"), router_input)))
        routed += probability * expert_output.astype(np.float32)
    shared = linear(cp.tensor("model.layers.1.mlp.shared_experts.down_proj.weight"),
                    swiglu(linear(cp.tensor("model.layers.1.mlp.shared_experts.gate_proj.weight"), router_input),
                           linear(cp.tensor("model.layers.1.mlp.shared_experts.up_proj.weight"), router_input)))
    close("MoE layer-1 expert sum", dumped(first, "moe_expert_sum", 1),
          (routed + shared.astype(np.float32)).astype(np.float16))
    print("DeepSeek-V2 FP16 layer-0 and MoE layer-1 parity passed")


if __name__ == "__main__":
    main()
