"""Fetch the ML.ENERGY v3 data used by notebooks/mlenergy-comparison.ipynb.

Two sources, both written under results/external/mlenergy/ (git-ignored):

1. leaderboard/  Compiled per-config results (stable runs only), public:
                 github.com/ml-energy/leaderboard, public/data/models/*.json.
2. raw/          Raw runs (results.json + prometheus.json) for the two models we compare
                 run-by-run, from the gated HF dataset ml-energy/benchmark-v3 (~0.9 GB).
                 Needs an HF token with access (`hf auth login`).

Run from the repo root:
    uv run --no-project --with huggingface_hub python notebooks/fetch_mlenergy.py [--skip-raw]
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

OUT = Path("results/external/mlenergy")
LEADERBOARD_REPO = "https://github.com/ml-energy/leaderboard.git"
HF_DATASET = "ml-energy/benchmark-v3"
RAW_PATTERNS = [
    "README.md",
    "configs/vllm/gpqa/openai/gpt-oss-120b/*",
    "configs/vllm/lm-arena-chat/google/gemma-3-27b-it/*",
    "llm/h100/*/gpqa/results/openai/gpt-oss-120b/H100/num_gpus+1+*",
    "llm/h100/*/lm-arena-chat/results/google/gemma-3-27b-it/H100/num_gpus+1+*",
]


def fetch_leaderboard() -> None:
    dest = OUT / "leaderboard"
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["git", "clone", "-q", "--depth", "1", LEADERBOARD_REPO, tmp], check=True)
        rev = subprocess.run(["git", "-C", tmp, "rev-parse", "HEAD"], check=True,
                             capture_output=True, text=True).stdout.strip()
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(Path(tmp) / "public/data", dest)
    (dest / "REVISION").write_text(rev + "\n")
    print(f"leaderboard data @ {rev[:12]} -> {dest}")


def fetch_raw() -> None:
    from huggingface_hub import HfApi, snapshot_download

    dest = OUT / "raw"
    snapshot_download(HF_DATASET, repo_type="dataset", local_dir=dest, allow_patterns=RAW_PATTERNS)
    rev = HfApi().dataset_info(HF_DATASET).sha
    (dest / "REVISION").write_text(rev + "\n")
    print(f"raw runs @ {rev[:12]} -> {dest}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--skip-raw", action="store_true", help="only fetch the public leaderboard data")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fetch_leaderboard()
    if not args.skip_raw:
        fetch_raw()
