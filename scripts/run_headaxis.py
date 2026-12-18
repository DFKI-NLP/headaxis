#!/usr/bin/env python3
"""Run HeadAxis extraction, fitting, and held-out scoring end to end."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def run(command, env):
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), check=True, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model-label", required=True,
                        help="Table label, for example mistral, 7b, or qwen")
    parser.add_argument("--model", required=True,
                        help="Hugging Face model ID or local model directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--shards", type=int, default=1,
                        help="Extraction shards run sequentially in this process")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.shards < 1 or args.jobs < 1:
        parser.error("--shards and --jobs must be positive")
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    extraction = args.output / "extraction"
    fit = args.output / "fit"
    args.output.mkdir(parents=True)
    manifest = {
        "train": str(args.train.resolve()),
        "test": str(args.test.resolve()),
        "dataset": args.dataset,
        "model_label": args.model_label,
        "model": args.model,
        "shards": args.shards,
    }
    (args.output / "command.json").write_text(json.dumps(manifest, indent=2) + "\n")
    try:
        for shard in range(args.shards):
            run([
                sys.executable, root / "scripts/extract_headaxis.py",
                "--input", args.train, args.test,
                "--model", args.model,
                "--output", extraction / f"shard_{shard:03d}",
                "--shard-index", shard,
                "--shard-count", args.shards,
            ], env)
        command = [
            sys.executable, root / "scripts/run_headaxis_shards.py",
            "--extractions", extraction,
            "--train", args.train,
            "--test", args.test,
            "--dataset", args.dataset,
            "--model", args.model_label,
            "--extraction-model", args.model,
            "--output", fit,
            "--jobs", args.jobs,
        ]
        run(command, env)
    except BaseException:
        (args.output / "FAILED").write_text("Pipeline did not complete. Inspect subprocess output.\n")
        raise
    (args.output / "COMPLETE").write_text("HeadAxis extraction and fit completed.\n")


if __name__ == "__main__":
    main()
