#!/usr/bin/env python3
"""Download the MORSE state encoder from Hugging Face Hub."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--cache-dir", default="ckpts/llm")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(repo_id=args.model, cache_dir=str(cache_dir))
    print(f"downloaded {args.model} -> {path}")


if __name__ == "__main__":
    main()
