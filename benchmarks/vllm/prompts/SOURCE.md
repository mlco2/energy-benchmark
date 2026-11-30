# lm-arena-chat-1000.jsonl

Prompts for the `realistic` block of the vLLM energy sweeps (`vllm bench serve --dataset-name custom`, one `{"prompt": ...}` per line).

- Dataset: `lmarena-ai/arena-human-preference-100k` (public, not gated), revision `72e85b3ddc9c81bf7b659d6b03d4126dfd8fb34a`, file `data/arena-explorer-preference-100k.parquet` (sha256 `d4c95e481b42920a19ff10eeaf1d81310b7feefb69433dffdb3af39c2c9291df`).
- Why this dataset: ML.ENERGY v3's `lm-arena-chat` workload (github.com/ml-energy/benchmark, commit `c1d6557fbf7c7c495749b0fcf649f71774eabde9`, `mlenergy/benchmark/llm/workloads.py::LMArenaChat`) uses it.
- Licence: user prompts are CC-BY-4.0 (dataset card); model outputs, which we do not use, follow the providers' terms. Attribution: LMArena, "Arena Explorer" (Tang, Chiang, Angelopoulos, 2025).
- Selection: first user turn of `conversation_a`, any language (the source does not filter by language), stripped, non-empty, at most 16,000 characters, exact duplicates removed (88,060 candidates), then 1,000 sampled with `random.Random(0)`.
- Differences from ML.ENERGY: they take every turn of each conversation with history; we take first turns only. The 16,000-character cap is ours.
- Reproduce: `uv run --no-project --with pyarrow python -I benchmarks/vllm/prompts/make_prompts.py --download-dir <fresh empty dir>`.
