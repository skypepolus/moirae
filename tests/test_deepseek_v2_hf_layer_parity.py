#!/usr/bin/env python3
"""Report the first Metal decoder-layer output diverging from HF reference."""
import argparse
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM

from test_deepseek_v2_fp16_parity import records, steps, dumped

OFFICIAL_HELLO_IDS = [100000, 5726, 25, 37727, 185, 185, 77398, 25]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True, type=Path)
    p.add_argument("--dump", required=True, type=Path)
    p.add_argument("--tolerance", type=float, default=0.03)
    a = p.parse_args()
    metal_steps = steps(records(a.dump))
    ids = [int(dumped(s, "token", 0xFFFFFFFF)[0]) for s in metal_steps[:8]]
    if ids != OFFICIAL_HELLO_IDS:
        raise SystemExit(f"dump token contract mismatch: {ids!r}")
    model = AutoModelForCausalLM.from_pretrained(
        a.model_dir, trust_remote_code=True, local_files_only=True,
        dtype=torch.float16, low_cpu_mem_usage=True).to("mps").eval()
    with torch.inference_mode():
        ref = model(input_ids=torch.tensor([ids], device="mps"),
                    use_cache=False, output_hidden_states=True)
    final_step = metal_steps[7]
    for layer in range(27):
        # The reference's last hidden state is taken after the final RMSNorm.
        actual = (dumped(final_step, "final_norm", 27) if layer == 26 else
                  dumped(final_step, "layer_output", layer)).astype(np.float32)
        expected = ref.hidden_states[layer + 1][0, -1].float().cpu().numpy()
        rms = float(np.sqrt(np.mean((actual - expected) ** 2)))
        print(f"layer {layer}: rms={rms:.7g}")
        if rms > a.tolerance:
            print(f"FIRST_DIVERGENT_LAYER={layer}")
            return
    logits = ref.logits[0, -1].float().cpu()
    print("HF_TOP20=" + ",".join(map(str, torch.topk(logits, 20).indices.tolist())))


if __name__ == "__main__":
    main()
