#!/usr/bin/env python3
"""Config-driven entry point for MORSE Router evaluation and generation."""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path


def config_to_args(
    path: Path, section: str, skip_keys: set[str] | None = None
) -> list[str]:
    with path.open(encoding="utf-8") as handle:
        config = json.load(handle)

    if "task" not in config:
        raise ValueError(f"missing 'task' in {path}")

    items = [("task", config["task"])]
    for name in ("common", section):
        values = config.get(name, {})
        if not isinstance(values, dict):
            raise TypeError(f"'{name}' in {path} must be a JSON object")
        items.extend(values.items())

    skip_keys = skip_keys or set()
    cli_args: list[str] = []
    for key, value in items:
        if key in skip_keys:
            continue
        if value is None or value is False or value == "":
            continue
        cli_args.append(f"--{key}")
        if value is not True:
            cli_args.append(str(value))
    return cli_args


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate or generate molecules with a MORSE Router checkpoint."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--greedy",
        action="store_true",
        help="disable the config's sampled evaluation and use greedy actions",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the resolved evaluation command without running it",
    )
    args, overrides = parser.parse_known_args()

    config_path = args.config.expanduser().resolve()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    if not config_path.is_file():
        parser.error(f"config not found: {config_path}")
    if not args.dry_run and not checkpoint_path.is_file():
        parser.error(f"checkpoint not found: {checkpoint_path}")

    command = [
        sys.executable,
        "-m",
        "morse.router.evaluate",
        *config_to_args(
            config_path,
            "evaluate",
            skip_keys={"sample"} if args.greedy else None,
        ),
        "--policy",
        str(checkpoint_path),
        *overrides,
    ]
    print(f"[MORSE] evaluate config: {config_path}")
    print(f"[MORSE] checkpoint: {checkpoint_path}")
    print(f"[MORSE] command: {shlex.join(command)}", flush=True)
    if args.dry_run:
        return 0
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
