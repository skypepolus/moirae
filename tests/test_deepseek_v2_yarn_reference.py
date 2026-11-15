#!/usr/bin/env python3
"""Check Moirae's YaRN RoPE reference against the checkpoint's own module.

The FP16 parity reference shares its math with the Metal kernel, so this test
anchors that math to the published implementation instead.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from test_deepseek_v2_fp16_parity import HEADS, NOPE, ROPE, rope, yarn_inv_freq


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True, type=Path)
    args = parser.parse_args()
    module_class = get_class_from_dynamic_module(
        "modeling_deepseek.DeepseekV2YarnRotaryEmbedding", str(args.model_dir))
    module = get_class_from_dynamic_module(
        "modeling_deepseek.DeepseekV2Model", str(args.model_dir)).__module__
    apply_rotary = getattr(__import__("sys").modules[module], "apply_rotary_pos_emb")
    embedding = module_class(
        ROPE, max_position_embeddings=2048, base=10000, device="cpu",
        scaling_factor=40, original_max_position_embeddings=4096,
        beta_fast=32, beta_slow=1, mscale=0.707, mscale_all_dim=0.707)
    expected = embedding.inv_freq.numpy()
    actual = np.asarray(yarn_inv_freq(), dtype=np.float32)
    np.testing.assert_allclose(actual, expected, rtol=1e-5)
    print(f"YaRN inv_freq matches reference ({len(actual)} entries)")

    generator = np.random.default_rng(0)
    for position in (1, 7, 100, 1000):
        q = generator.standard_normal((HEADS, NOPE + ROPE)).astype(np.float16)
        key = generator.standard_normal(ROPE).astype(np.float16)
        q_t = torch.from_numpy(q[:, NOPE:].astype(np.float32)).view(1, HEADS, 1, ROPE)
        k_t = torch.from_numpy(key.astype(np.float32)).view(1, 1, 1, ROPE)
        cos, sin = embedding(q_t, seq_len=position + 1)
        ids = torch.tensor([[position]])
        q_ref, k_ref = apply_rotary(q_t, k_t, cos, sin, ids)
        rope(q, key, position)
        np.testing.assert_allclose(q[:, NOPE:].astype(np.float32),
                                   q_ref.view(HEADS, ROPE).numpy(), atol=4e-3)
        np.testing.assert_allclose(key.astype(np.float32),
                                   k_ref.view(ROPE).numpy(), atol=4e-3)
    print("YaRN rotation layout matches reference at positions 1, 7, 100, 1000")


if __name__ == "__main__":
    main()
