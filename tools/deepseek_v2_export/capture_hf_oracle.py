#!/usr/bin/env python3
"""Capture a deterministic DeepSeek-V2-Lite-Chat greedy-decoding oracle.

Renders the official chat template for one user message, tokenizes it with the
checkpoint's tokenizer.json, and records Hugging Face greedy token IDs.  Each
step recomputes the full prefix without a KV cache: the checkpoint's remote
code predates the cache API of current Transformers releases.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

BOS = "<\uff5cbegin\u2581of\u2581sentence\uff5c>"
EOS_ID = 100001
TOP = 5


def choose_device(name):
    if name == "auto":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable")
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Output .npz path")
    parser.add_argument("--prompt", default="Hello", help="User message text")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--full", action="store_true",
                        help="Also store full logits and per-layer hidden states")
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens <= 512:
        raise SystemExit("--max-new-tokens must be 1..512")

    config_path = args.model_dir / "config.json"
    if not config_path.is_file():
        raise SystemExit(f"missing model config: {config_path}")
    rendered = f"{BOS}User: {args.prompt}\n\nAssistant:"
    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    prompt_ids = tokenizer.encode(rendered, add_special_tokens=False).ids

    device = choose_device(args.device)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, trust_remote_code=True, local_files_only=True,
        dtype=torch.float16, low_cpu_mem_usage=True).to(device).eval()

    token_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated, top_ids, top_logits, hidden_states, logits = [], [], [], [], []
    ended_with_eos = False
    with torch.inference_mode():
        for _ in range(args.max_new_tokens):
            result = model(input_ids=token_ids, use_cache=False,
                           output_hidden_states=args.full, return_dict=True)
            last = result.logits[0, -1].float()
            best = torch.topk(last, TOP)
            top_ids.append(best.indices.cpu().numpy())
            top_logits.append(best.values.cpu().numpy())
            if args.full:
                logits.append(last.cpu().numpy())
                hidden_states.append(np.stack(
                    [state[0, -1].float().cpu().numpy() for state in result.hidden_states]))
            next_token = int(best.indices[0].item())
            if next_token == EOS_ID:
                ended_with_eos = True
                break
            generated.append(next_token)
            token_ids = torch.cat(
                (token_ids, torch.tensor([[next_token]], dtype=torch.long, device=device)), dim=1)

    arrays = {
        "prompt_ids": np.asarray(prompt_ids, dtype=np.uint32),
        "generated_ids": np.asarray(generated, dtype=np.uint32),
        "top_ids": np.asarray(top_ids, dtype=np.uint32),
        "top_logits": np.asarray(top_logits, dtype=np.float32),
    }
    if args.full:
        arrays["logits"] = np.asarray(logits, dtype=np.float32)
        arrays["hidden_states"] = np.asarray(hidden_states, dtype=np.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    metadata = {
        "user_prompt": args.prompt,
        "rendered_prompt": rendered,
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "device": device,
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
