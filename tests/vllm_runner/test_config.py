from pathlib import Path

import pytest
import yaml

from energy_benchmark.vllm_runner.config import Config, expand_grid, load_sweep

FULL = {
    "name": "full",
    "model": {
        "model_id": "org/model",
        "revision": "abc",
        "architecture": "dense",
        "total_params_b": 1.0,
        "active_params_b": 1.0,
        "weight_precision": "bf16",
        "max_model_len": 131072,
    },
    "gpu": "H100!",
    "gpu_count": 1,
    "expected_gpu": "NVIDIA H100 80GB HBM3",
    "vllm_args": [],
    "blocks": ["batch", "input", "prefill", "output", "realistic"],
    "repeats_of": "batch-b64-i1024-o512-r0",
    "repeats": 3,
}


def _write(tmp_path: Path, data: dict) -> Path:
    p = tmp_path / "sweep.yaml"
    p.write_text(yaml.safe_dump(data))
    return p


@pytest.fixture
def full_sweep(tmp_path):
    return load_sweep(_write(tmp_path, FULL))


def test_full_grid_has_18_unique_configs_plus_2_repeats(full_sweep):
    grid = expand_grid(full_sweep)
    keys = [c.key for c, _ in grid]
    assert len(keys) == len(set(keys)) == 20  # 18 + 2 repeats of batch-b64-i1024-o512
    assert sum(1 for c, _ in grid if c.block == "batch") == 6 + 2
    assert {c.max_num_seqs for c, _ in grid if c.block == "batch"} == {8, 16, 32, 64, 128, 256}


def test_input_sweep_shares_b64_1024_512_with_batch(full_sweep):
    inputs = sorted(c.input_len for c, _ in expand_grid(full_sweep) if c.block == "input")
    assert inputs == [256, 4096, 16384]


def test_prefill_block_has_output_1(full_sweep):
    pre = [c for c, _ in expand_grid(full_sweep) if c.block == "prefill"]
    assert sorted(c.input_len for c in pre) == [256, 1024, 4096, 16384]
    assert all(c.output_len == 1 and c.max_num_seqs == 64 for c in pre)


def test_output_sweep(full_sweep):
    out = [c for c, _ in expand_grid(full_sweep) if c.block == "output"]
    assert sorted(c.output_len for c in out) == [64, 256, 2048, 4096]
    assert all(c.input_len == 512 for c in out)


def test_realistic_block(full_sweep):
    real = [c for c, _ in expand_grid(full_sweep) if c.block == "realistic"]
    assert len(real) == 1
    assert real[0].input_len is None and real[0].output_len == 4096
    assert real[0].dataset == "lm-arena-chat" and real[0].max_num_seqs == 64
    assert real[0].key == "realistic-b64-arena-o4096-r0"


def test_concurrency_is_1_5x():
    c = Config(block="batch", max_num_seqs=8, input_len=1024, output_len=512, dataset="random")
    assert c.concurrency == 12


def test_config_over_context_is_skipped(full_sweep):
    full_sweep.model.max_model_len = 8192
    skipped = {c.key: r for c, r in expand_grid(full_sweep) if r}
    assert "prefill-b64-i16384-o1-r0" in skipped
    assert "max_model_len" in skipped["prefill-b64-i16384-o1-r0"]
    assert "realistic-b64-arena-o4096-r0" not in skipped


def test_realistic_skipped_when_cap_exceeds_context(full_sweep):
    full_sweep.model.max_model_len = 2048
    skipped = {c.key for c, r in expand_grid(full_sweep) if r}
    assert "realistic-b64-arena-o4096-r0" in skipped


@pytest.mark.parametrize("name", ["pilot-lfm2.5-24b-a2b"])
def test_pilot_yaml_batch_subset_and_repeats(name):
    pilot = load_sweep(Path(__file__).parents[2] / f"benchmarks/vllm/{name}.yaml")
    assert pilot.batch_subset == [8, 64, 256]
    grid = expand_grid(pilot)
    assert [c.key for c, _ in grid] == [
        "batch-b8-i1024-o512-r0",
        "batch-b64-i1024-o512-r0",
        "batch-b256-i1024-o512-r0",
        "batch-b64-i1024-o512-r1",
        "batch-b64-i1024-o512-r2",
    ]
    assert all(r is None for _, r in grid)


def test_batch_subset_defaults_to_none(full_sweep):
    assert full_sweep.batch_subset is None


def test_region_defaults_to_eu_north_and_accepts_null():
    from energy_benchmark.vllm_runner.config import ModelSpec, Sweep
    m = ModelSpec(model_id="m/x", revision="abc", architecture="dense", total_params_b=8,
                  active_params_b=8, weight_precision="bf16", max_model_len=8192)
    kw = dict(name="s", model=m, gpu="H100", gpu_count=1, expected_gpu="H100", vllm_args=[],
              blocks=["batch"])
    assert Sweep(**kw).region == "eu-north"
    assert Sweep(**kw, region=None).region is None
