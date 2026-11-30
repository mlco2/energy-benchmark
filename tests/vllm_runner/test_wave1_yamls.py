import re
from pathlib import Path

import pytest

from energy_benchmark.vllm_runner.config import expand_grid, load_sweep

ROOT = Path(__file__).parents[2]
VLLM_DIR = ROOT / "benchmarks/vllm"
ALL_YAMLS = sorted(VLLM_DIR.glob("*.yaml"))
LARGE_YAMLS = [p for p in ALL_YAMLS if p.stem.endswith("-8xh200")]
WAVE_YAMLS = [p for p in ALL_YAMLS if not p.name.startswith("pilot-") and p not in LARGE_YAMLS]


def test_wave_yamls_present():
    assert {p.name for p in WAVE_YAMLS} == {
        "lfm2.5-24b-a2b.yaml", "qwen3.8-27b.yaml", "gemma-4-26b-a4b-it.yaml",
        "gemma-4-31b-it.yaml", "gpt-oss-120b.yaml", "gemma-4-31b-it-h200.yaml",
    }


@pytest.mark.parametrize("path", WAVE_YAMLS, ids=lambda p: p.name)
def test_wave_yaml_loads_and_expands(path):
    sweep = load_sweep(path)
    assert re.fullmatch(r"[0-9a-f]{40}", sweep.model.revision)
    # H100s are pinned with "!" (no silent H200 upgrade); the H200 sweep is the user's choice for
    # Gemma-4-31B (2026-11-20), whose bf16 weights leave too little KV on one H100.
    expected = {"gemma-4-31b-it-h200.yaml": ("H200", "NVIDIA H200")}.get(
        path.name, ("H100!", "NVIDIA H100 80GB HBM3"))
    assert (sweep.gpu, sweep.expected_gpu) == expected and sweep.gpu_count == 1
    assert len(expand_grid(sweep)) >= 18
    assert sweep.region == "eu-north"
    assert sweep.realistic_prompts == "benchmarks/vllm/prompts/lm-arena-chat-1000.jsonl"
    assert (ROOT / sweep.realistic_prompts).is_file()


@pytest.mark.parametrize("path", ALL_YAMLS, ids=lambda p: p.name)
def test_vllm_args_max_model_len_matches_model(path):
    sweep = load_sweep(path)
    args = sweep.vllm_args
    if "--max-model-len" in args:
        assert int(args[args.index("--max-model-len") + 1]) == sweep.model.max_model_len


@pytest.mark.parametrize("path", WAVE_YAMLS, ids=lambda p: p.name)
def test_wave_yaml_max_model_len_and_no_speculative(path):
    sweep = load_sweep(path)
    assert "--max-model-len" in sweep.vllm_args
    # Gemma-4-31B on 1xH100: vLLM's own estimate (14336) after 32768 failed to allocate KV
    # (2026-11-20); its 16384-input configs are skipped by expand_grid.
    floor = {"gemma-4-31b-it.yaml": 14336}.get(path.name, 32768)
    assert sweep.model.max_model_len >= floor
    assert not any("speculative" in a for a in sweep.vllm_args)


def test_gpt_oss_has_explicit_reasoning_parser():
    args = load_sweep(VLLM_DIR / "gpt-oss-120b.yaml").vllm_args
    assert args[args.index("--reasoning-parser") + 1] == "openai_gptoss"


def test_large_yamls_present():
    assert {p.name for p in LARGE_YAMLS} == {"deepseek-v4.1-flash-8xh200.yaml", "glm-5.3-8xh200.yaml"}


@pytest.mark.parametrize("path", LARGE_YAMLS, ids=lambda p: p.name)
def test_large_yaml_8xh200_batch_only(path):
    sweep = load_sweep(path)
    assert re.fullmatch(r"[0-9a-f]{40}", sweep.model.revision)
    assert (sweep.gpu, sweep.gpu_count, sweep.expected_gpu) == ("H200", 8, "NVIDIA H200")
    args = sweep.vllm_args
    assert args[args.index("--tensor-parallel-size") + 1] == "8"
    assert int(args[args.index("--max-model-len") + 1]) == sweep.model.max_model_len == 32768
    assert not any("speculative" in a or "offload" in a for a in args)
    assert sweep.vllm_env == {"VLLM_ENGINE_READY_TIMEOUT_S": "3600"}
    # unpinned (user decision 2026-11-20: eu-north is ~1.75x list price); no facility attached
    assert sweep.region is None
    assert [c.key for c, _ in expand_grid(sweep)] == [
        f"batch-b{b}-i1024-o512-r0" for b in (8, 16, 32, 64, 128, 256)]
