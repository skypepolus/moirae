#!/usr/bin/env python3
"""Capture a greedy-decoding oracle for the Qwen 2.5, DeepSeek-R1 or Granite engines.

Runs the original Hugging Face checkpoint in FP16 on the same prompt layout the
Moirae input frontend produces and records the greedy token IDs.  Each step
recomputes the full prefix without a KV cache.  The output format matches
tools/deepseek_v2_export/capture_hf_oracle.py and is consumed by
tests/test_greedy_oracle.py.

The capture refuses to run if the model's own chat template renders the
conversation differently from the Moirae frontend.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

# BitNet's reference wraps its quantizers in torch.compile, which needs a
# working C++ toolchain; eager execution gives the same results.
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TOP = 5
# Engines whose reference must use plain ("eager") attention. With Transformers
# 4.57.6 on MPS, Granite 4.0 H's default attention path lets the first token's
# output differ from its own value projection by about 66%; eager agrees.
EAGER_ATTENTION = {"granite-h"}
# Ternary-weight engines are captured in FP32, where their integer products are exact.
FP32 = {"bitnet", "falcon3", "codestral", "zamba2"}
# Engines whose slow tokenizer needs protobuf to load through Transformers: the
# rendered prompt is tokenized with the tokenizers library instead. Its layout
# is the model's chat template with add_generation_prompt, checked by hand.
TOKENIZERS_LIBRARY = {"zamba2", "jamba"}
# Extra from_pretrained arguments. Jamba's configuration asks for the mamba_ssm
# CUDA kernels; without them Transformers needs to be told to use its own code.
MODEL_ARGUMENTS = {"jamba": {"use_mamba_kernels": False}}
# Name of the final norm module, for --resident-layers.
FINAL_NORM = {"jamba": ["model.final_layernorm"]}
# Engines whose reference is run one token at a time through its cache.
# Transformers 4.57.6 evaluates Zamba2's Mamba layers in chunks of 256 tokens
# when given a whole sequence, and its results from the second chunk on differ
# from the recurrence (13% in the hidden state five layers in, on a 315-token
# prompt; one chunk spanning the prompt, or one token at a time, agree with
# each other). Feeding single tokens uses the plain recurrence throughout.
INCREMENTAL = {"zamba2"}
# Engines whose tokenizer has no chat template (and needs protobuf to load through
# Transformers): control token IDs placed before and after the user text.
MANUAL_PROMPT = {"codestral": ([1, 3], [4])}  # <s>[INST] ... [/INST]
# Models trained with mamba_ssm's grouped gated norm. Transformers 4.57.6
# normalizes across the whole inner width instead, which roughly doubles this
# model's loss on code (1.83 against 0.97 on a 549-token sample), so the
# reference is patched to normalize within each of the model's groups.
GROUPED_MAMBA_NORM = {"codestral"}
# Engines whose prompt starts with the BOS token the tokenizer adds, as in the model card's usage.
WITH_BOS = {"bitnet"}
# engine -> (messages before the user turn, the frontend's rendering, stop token IDs)
ENGINES = {
    "qwen": (
        [{"role": "system", "content": "You are a helpful assistant."}],
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
        (151643, 151645),
    ),
    "deepseek-r1": (
        [],
        "<\uff5cbegin\u2581of\u2581sentence\uff5c><\uff5cUser\uff5c>{prompt}"
        "<\uff5cAssistant\uff5c><think>\n",
        (151643,),
    ),
    "r1-llama": (
        [],
        "<\uff5cbegin\u2581of\u2581sentence\uff5c><\uff5cUser\uff5c>{prompt}"
        "<\uff5cAssistant\uff5c><think>\n",
        (128001, 128009),
    ),
    # Thinking mode, the template's default; the frontend opens the <think> block.
    "granite": (
        [],
        "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n",
        (100257,),
    ),
    "granite-h": (
        [],
        "<|start_of_role|>system<|end_of_role|>You are a helpful assistant. Please ensure "
        "responses are professional, accurate, and safe.<|end_of_text|>\n"
        "<|start_of_role|>user<|end_of_role|>{prompt}<|end_of_text|>\n"
        "<|start_of_role|>assistant<|end_of_role|>",
        (100257,),
    ),
    "bitnet": (
        [],
        "User: {prompt}<|eot_id|>Assistant: ",
        (128009, 128001),
    ),
    "falcon3": (
        [],
        "<|user|>\n{prompt}\n<|assistant|>\n",
        (11,),
    ),
    "codestral": (
        [],
        "<s>[INST] {prompt}[/INST]",
        (2,),
    ),
    # A base model without a chat template: the text is continued after BOS.
    "jamba": (
        [],
        "<|startoftext|>{prompt}",
        (2,),
    ),
    "zamba2": (
        [],
        "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
        (2,),
    ),
}


def patch_grouped_mamba_norm(groups):
    """Makes Transformers' Mamba2 gated norm normalize within each group, as mamba_ssm does."""
    from transformers.models.mamba2 import modeling_mamba2

    def forward(self, hidden_states, gate=None):
        dtype = hidden_states.dtype
        values = hidden_states.to(torch.float32)
        if gate is not None:
            values = values * torch.nn.functional.silu(gate.to(torch.float32))
        shape = values.shape
        grouped = values.reshape(*shape[:-1], groups, shape[-1] // groups)
        grouped = grouped * torch.rsqrt(grouped.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * grouped.reshape(shape).to(dtype)

    modeling_mamba2.MambaRMSNormGated.forward = forward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=sorted(ENGINES), required=True)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Output .npz path")
    parser.add_argument("--prompt", default="Hello", help="User message text")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--resident-layers", type=int,
                        help="for a model larger than memory: keep this many decoder layers on "
                             "the device and read the rest from the checkpoint on every pass")
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens <= 512:
        raise SystemExit("--max-new-tokens must be 1..512")

    prefix, layout, stop_ids = ENGINES[args.engine]
    if args.engine in MANUAL_PROMPT:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
        before, after = MANUAL_PROMPT[args.engine]
        rendered = layout.format(prompt=args.prompt)
        prompt_ids = before + tokenizer.encode(args.prompt, add_special_tokens=False).ids + after
    elif args.engine in TOKENIZERS_LIBRARY:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
        rendered = layout.format(prompt=args.prompt)
        prompt_ids = tokenizer.encode(rendered, add_special_tokens=False).ids
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
        messages = prefix + [{"role": "user", "content": args.prompt}]
        rendered = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        expected = layout.format(prompt=args.prompt)
        if rendered != expected:
            raise SystemExit("chat template differs from the Moirae frontend layout:\n"
                             f"  template: {rendered!r}\n  frontend: {expected!r}")
        prompt_ids = tokenizer(rendered, add_special_tokens=args.engine in WITH_BOS)["input_ids"]
    if args.engine in GROUPED_MAMBA_NORM:
        patch_grouped_mamba_norm(json.loads((args.model_dir / "config.json").read_text())["n_groups"])
    dtype = torch.float32 if args.engine in FP32 else torch.float16

    extra = {"attn_implementation": "eager"} if args.engine in EAGER_ATTENTION else {}
    extra.update(MODEL_ARGUMENTS.get(args.engine, {}))
    if args.resident_layers is None:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_dir, local_files_only=True, dtype=dtype,
            low_cpu_mem_usage=True, **extra).to(args.device).eval()
    else:
        layers = json.loads((args.model_dir / "config.json").read_text())["num_hidden_layers"]
        device_map = {"model.embed_tokens": args.device, "lm_head": args.device}
        for name in FINAL_NORM.get(args.engine, ["model.norm", "model.rotary_emb"]):
            device_map[name] = args.device
        for layer in range(layers):
            device_map[f"model.layers.{layer}"] = args.device if layer < args.resident_layers else "disk"
        model = AutoModelForCausalLM.from_pretrained(
            args.model_dir, local_files_only=True, dtype=dtype, device_map=device_map,
            offload_folder=str(args.output.parent / "offload"), **extra).eval()

    token_ids = torch.tensor([prompt_ids], dtype=torch.long, device=args.device)
    generated, top_ids, top_logits = [], [], []
    ended_with_eos = False
    past, pending = None, list(prompt_ids)
    with torch.inference_mode():
        for _ in range(args.max_new_tokens):
            if args.engine in INCREMENTAL:
                for token in pending:
                    output = model(input_ids=torch.tensor([[token]], dtype=torch.long, device=args.device),
                                   past_key_values=past, use_cache=True)
                    past = output.past_key_values
                last = output.logits[0, -1].float()
            else:
                last = model(input_ids=token_ids, use_cache=False).logits[0, -1].float()
            best = torch.topk(last, TOP)
            top_ids.append(best.indices.cpu().numpy())
            top_logits.append(best.values.cpu().numpy())
            next_token = int(best.indices[0].item())
            if next_token in stop_ids:
                ended_with_eos = True
                break
            generated.append(next_token)
            pending = [next_token]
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
        "config_sha256": hashlib.sha256((args.model_dir / "config.json").read_bytes()).hexdigest(),
        "device": args.device,
        "dtype": str(dtype).split(".")[-1],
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
