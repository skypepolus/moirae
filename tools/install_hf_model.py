#!/usr/bin/env python3
"""Install a supported Moirai auxiliary model under Moirae's model directory."""

import argparse
from pathlib import Path

MODELS = {
    "all-MiniLM-L6-v2": {
        "repo_id": "sentence-transformers/all-MiniLM-L6-v2",
        "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "allow_patterns": [
            "config.json",
            "config_sentence_transformers.json",
            "sentence_bert_config.json",
            "modules.json",
            "1_Pooling/config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.txt",
        ],
    },
    "deepset-tinyroberta-squad2": {
        "repo_id": "deepset/tinyroberta-squad2",
        "revision": "12b287c9df677e28b07f0a023850dba68c997dbf",
        "allow_patterns": [
            "config.json",
            "merges.txt",
            "model.safetensors",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
        ],
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("all", *MODELS))
    parser.add_argument("--prefix", type=Path, default=Path("~/.moirae"))
    args = parser.parse_args()
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit("install huggingface-hub in the selected Python environment") from exc
    prefix = args.prefix.expanduser()
    models = MODELS if args.model == "all" else {args.model: MODELS[args.model]}
    for name, spec in models.items():
        destination = prefix / "models" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=spec["repo_id"],
            revision=spec["revision"],
            local_dir=destination,
            allow_patterns=spec["allow_patterns"],
        )
        print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
