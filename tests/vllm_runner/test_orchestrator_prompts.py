"""The realistic config gets the sweep's prompts file; other configs get None."""
import pytest

import energy_benchmark.vllm_runner.orchestrator as o
from energy_benchmark.vllm_runner.config import Config
from energy_benchmark.vllm_runner.orchestrator import resolve_prompts, run_sweep

from .test_orchestrator import (
    EVENTS, TINY, Clock, FakeCC, FakePoller, FakeReader, FakeSampler, FakeServer, Load,
    cfg, lines, make_sweep,
)


def arena_cfg(b=64):
    return Config(block="realistic", max_num_seqs=b, input_len=None, output_len=4096,
                  dataset="lm-arena-chat")


class PromptsLoad(Load):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.prompts = {}

    def calibrate(self, c, model_id, base_url, out_dir, prompts_path=None):
        self.prompts.setdefault(c.key, []).append(("calib", prompts_path))
        return super().calibrate(c, model_id, base_url, out_dir, prompts_path)

    def __call__(self, c, model_id, base_url, out_dir, num_prompts, prompts_path=None):
        self.prompts.setdefault(c.key, []).append(("load", prompts_path))
        return super().__call__(c, model_id, base_url, out_dir, num_prompts, prompts_path)


def _run(tmp_path, monkeypatch, sweep, cs, load):
    FakeServer.instances = []
    EVENTS.clear()
    monkeypatch.setattr(o, "expand_grid", lambda s: [(c, None) for c in cs])
    monkeypatch.setattr(o, "probe", lambda env=None, get=None: {})
    return run_sweep(
        sweep, tmp_path / "out", reader=FakeReader(),
        server_factory=lambda *a: FakeServer(*a), load_fn=load, calibrate_fn=load.calibrate,
        poller_factory=FakePoller, cc_factory=FakeCC, sleep=lambda s: None, clock=Clock(),
        timings=TINY, sampler_factory=lambda r: FakeSampler(), env={}, repo_root=tmp_path,
        reset_cache_fn=lambda url: None,
    )


def test_prompts_path_passed_only_to_realistic_config(tmp_path, monkeypatch):
    (tmp_path / "p").mkdir()
    (tmp_path / "p" / "prompts.jsonl").write_text('{"prompt": "hi"}\n')
    sweep = make_sweep(realistic_prompts="p/prompts.jsonl")
    cs = [cfg(64), arena_cfg()]
    load = PromptsLoad()
    path = _run(tmp_path, monkeypatch, sweep, cs, load)
    expected = str(tmp_path / "p" / "prompts.jsonl")
    assert {p for _, p in load.prompts[cs[0].key]} == {None}
    # warm-up uses the synthetic config, so only the measured calls reach the realistic one
    assert load.prompts[cs[1].key] == [("calib", expected), ("load", expected)]
    assert [l["status"] for l in lines(path)[:2]] == ["ok", "ok"]


def test_missing_prompts_file_fails_only_realistic_config(tmp_path, monkeypatch):
    sweep = make_sweep(realistic_prompts="nope/prompts.jsonl")
    cs = [cfg(64), arena_cfg(), cfg(64, in_len=256)]
    load = PromptsLoad()
    path = _run(tmp_path, monkeypatch, sweep, cs, load)
    ls = lines(path)
    assert [l["status"] for l in ls[:3]] == ["ok", "failed", "ok"]
    assert "realistic prompts file not found" in ls[1]["error"]
    assert cs[1].key not in load.prompts


def test_missing_prompts_file_does_not_fail_group_when_first_is_realistic(tmp_path, monkeypatch):
    sweep = make_sweep(realistic_prompts="nope/prompts.jsonl")
    cs = [arena_cfg(), cfg(64)]
    load = PromptsLoad()
    path = _run(tmp_path, monkeypatch, sweep, cs, load)
    ls = lines(path)
    assert [l["status"] for l in ls[:2]] == ["failed", "ok"]


def test_resolve_prompts_errors_and_none():
    with pytest.raises(ValueError, match="realistic_prompts"):
        resolve_prompts(make_sweep(), arena_cfg(), "/x")
    assert resolve_prompts(make_sweep(), cfg(8), "/x") is None
