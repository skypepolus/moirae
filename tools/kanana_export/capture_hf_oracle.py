#!/usr/bin/env python3
"""Capture a deterministic Kanana-2 30B greedy-decoding oracle.

Renders the model's own chat template for one user message and records the
greedy token IDs produced by Transformers' DeepseekV3ForCausalLM.  Each step
recomputes the full prefix without a KV cache, so the oracle does not depend
on the reference's cache handling.  The output format matches
tools/deepseek_v2_export/capture_hf_oracle.py.

The model card advises against greedy decoding for quality; it is used here
only because it is deterministic.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TOP = 5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Output .npz path")
    parser.add_argument("--prompt", default="Hello", help="User message text")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    # With Transformers 4.57.6 the default attention implementation fails on this
    # model with a shape error, so the plain ("eager") one is used.
    parser.add_argument("--attention", choices=("eager", "sdpa"), default="eager")
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens <= 512:
        raise SystemExit("--max-new-tokens must be 1..512")

    config_path = args.model_dir / "config.json"
    eos_id = json.loads(config_path.read_text())["eos_token_id"]
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    messages = [{"role": "user", "content": args.prompt}]
    rendered = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    prompt_ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, local_files_only=True, dtype=torch.float16,
        low_cpu_mem_usage=True, attn_implementation=args.attention).to(args.device).eval()

    token_ids = torch.tensor([prompt_ids], dtype=torch.long, device=args.device)
    generated, top_ids, top_logits = [], [], []
    ended_with_eos = False
    with torch.inference_mode():
        for _ in range(args.max_new_tokens):
            last = model(input_ids=token_ids, use_cache=False).logits[0, -1].float()
            best = torch.topk(last, TOP)
            top_ids.append(best.indices.cpu().numpy())
            top_logits.append(best.values.cpu().numpy())
            next_token = int(best.indices[0].item())
            if next_token == eos_id:
                ended_with_eos = True
                break
            generated.append(next_token)
            token_ids = torch.cat(
                (token_ids, torch.tensor([[next_token]], dtype=torch.long, device=args.device)), dim=1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        prompt_ids=np.asarray(prompt_ids, dtype=np.uint32),
        generated_ids=np.asarray(generated, dtype=np.uint32),
        top_ids=np.asarray(top_ids, dtype=np.uint32),
        top_logits=np.asarray(top_logits, dtype=np.float32))
    metadata = {
        "user_prompt": args.prompt,
        "rendered_prompt": rendered,
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "device": args.device,
        "dtype": "float16",
        "greedy": True,
        "max_new_tokens": args.max_new_tokens,
        "ended_with_eos": ended_with_eos,
    }
    args.output.with_suffix(args.output.suffix + ".json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(f"Captured HF oracle: {args.output}")
    print(f"Prompt tokens: {len(prompt_ids)}; generated: {len(generated)}"
          f"{' (EOS)' if ended_with_eos else ''}")
    print("Text: " + tokenizer.decode(generated))


if __name__ == "__main__":
    main()
