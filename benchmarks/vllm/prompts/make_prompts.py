"""Sample the realistic-block prompts: first user turns from LMArena human-preference chats.

ML.ENERGY v3's `lm-arena-chat` workload (ml-energy/benchmark, mlenergy/benchmark/llm/
workloads.py, class LMArenaChat) draws from `lmarena-ai/arena-human-preference-100k`,
train split, shuffled with seed 0. We use the same dataset, pinned to a revision, and
take the first user turn of `conversation_a` (one prompt per conversation).

Filters: non-empty after strip, <= MAX_CHARS characters (keeps input + the 4096-token
output cap inside max_model_len), exact-duplicate removal (first occurrence wins).
Then 1,000 prompts are sampled with random.Random(0), in file order.

Needs pyarrow, which is not a project dependency. Example:

    uv run --no-project --with pyarrow python -I benchmarks/vllm/prompts/make_prompts.py \
        --download-dir /tmp/fresh-empty-dir

The downloaded parquet is untrusted data: use a fresh directory outside the repo.
Output: benchmarks/vllm/prompts/lm-arena-chat-1000.jsonl, one {"prompt": ...} per line.
"""
import argparse
import hashlib
import json
import random
import urllib.request
from pathlib import Path

DATASET = "lmarena-ai/arena-human-preference-100k"
REVISION = "72e85b3ddc9c81bf7b659d6b03d4126dfd8fb34a"
FILE = "data/arena-explorer-preference-100k.parquet"
URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{FILE}"
N = 1000
SEED = 0
MAX_CHARS = 16000
OUT = Path(__file__).resolve().parent / "lm-arena-chat-1000.jsonl"


def first_user_prompts(parquet_path: Path) -> list[str]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet_path)
    seen: set[str] = set()
    prompts: list[str] = []
    for batch in pf.iter_batches(batch_size=2048, columns=["conversation_a"]):
        for conv in batch.column("conversation_a").to_pylist():
            if not conv:
                continue
            first = conv[0]
            if first.get("role") != "user":
                continue
            text = (first.get("content") or "").strip()
            if not text or len(text) > MAX_CHARS or text in seen:
                continue
            seen.add(text)
            prompts.append(text)
    return prompts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-dir", required=True, type=Path,
                    help="fresh scratch directory (outside the repo) for the parquet")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    args.download_dir.mkdir(parents=True, exist_ok=True)
    pq_path = args.download_dir / "arena.parquet"
    if not pq_path.exists():
        urllib.request.urlretrieve(URL, pq_path)
    print("parquet sha256:", hashlib.sha256(pq_path.read_bytes()).hexdigest())

    prompts = first_user_prompts(pq_path)
    print(f"{len(prompts)} unique non-empty first user prompts")
    sample = random.Random(SEED).sample(prompts, N)
    with open(args.out, "w") as f:
        for p in sample:
            f.write(json.dumps({"prompt": p}, ensure_ascii=False) + "\n")
    print(f"wrote {len(sample)} prompts to {args.out}")


if __name__ == "__main__":
    main()
