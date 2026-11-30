"""Prefix-cache contamination guards (R14): reset before measured loads, hit-rate field + gate,
realistic prompt cap."""
from pathlib import Path

import pytest

import energy_benchmark.vllm_runner.orchestrator as o
from energy_benchmark.vllm_runner.config import Config
from energy_benchmark.vllm_runner.gates import check_gates
from energy_benchmark.vllm_runner.load import build_bench_cmd
from energy_benchmark.vllm_runner.metrics import parse_metrics
from energy_benchmark.vllm_runner.orchestrator import reset_prefix_cache, run_sweep
from energy_benchmark.vllm_runner.record import window_fields
from energy_benchmark.vllm_runner.steady import MetricsSample, Window

from .test_orchestrator import (
    EVENTS, TINY, Clock, FakeCC, FakePoller, FakeReader, FakeSampler, FakeServer, Load,
    cfg, lines, make_sweep,
)
from .test_gates import rec, res

FIX = Path(__file__).parent / "fixtures"


# --- metrics parsing -------------------------------------------------------------------

def test_parses_prefix_cache_counters_from_real_fixture():
    s = parse_metrics((FIX / "metrics_real.txt").read_text(), 1.0)
    assert s.prefix_cache_queries == 2560.0
    assert s.prefix_cache_hits == 0.0


def test_missing_prefix_cache_counters_are_none():
    s = parse_metrics('vllm:num_requests_running{model_name="m"} 3\n', 0)
    assert s.prefix_cache_queries is None and s.prefix_cache_hits is None


def test_external_prefix_cache_counters_are_not_confused_with_local():
    text = (
        'vllm:external_prefix_cache_queries_total{engine="0"} 999\n'
        'vllm:external_prefix_cache_hits_total{engine="0"} 999\n'
    )
    s = parse_metrics(text, 0)
    assert s.prefix_cache_queries is None and s.prefix_cache_hits is None


# --- window field -----------------------------------------------------------------------

def _wf(samples):
    return window_fields(
        Window(10, 90, True), 1000.0, samples, block="batch", max_num_seqs=64,
        idle_power_w_per_gpu=100.0, num_gpus=1, avg_out=512.0,
    )


def _s(t, q, h):
    return MetricsSample(t=t, running=64, waiting=1, kv_usage=0.5, prompt_tokens_total=t * 10.0,
                         generation_tokens_total=t * 100.0, prefix_cache_queries=q, prefix_cache_hits=h)


def test_window_prefix_cache_hit_rate_is_delta_ratio():
    samples = [_s(t, 1000.0 + t * 100, 500.0 + t * 5) for t in range(0, 101)]
    # queries delta 8000, hits delta 400 over t=10..90
    assert _wf(samples)["window_prefix_cache_hit_rate"] == pytest.approx(0.05)


def test_window_prefix_cache_hit_rate_none_when_unavailable():
    samples = [_s(t, None, None) for t in range(0, 101)]
    assert _wf(samples)["window_prefix_cache_hit_rate"] is None


def test_window_prefix_cache_hit_rate_none_when_no_queries():
    samples = [_s(t, 5.0, 0.0) for t in range(0, 101)]
    assert _wf(samples)["window_prefix_cache_hit_rate"] is None


# --- gate ---------------------------------------------------------------------------------

def test_steady_gate_fails_on_prefix_cache_hits_over_5pct():
    ok, detail = res([rec() | {"window_prefix_cache_hit_rate": 0.051}])["steady_window"]
    assert not ok and "5.10%" in detail


def test_steady_gate_warns_between_1_and_5pct():
    ok, detail = res([rec() | {"window_prefix_cache_hit_rate": 0.011}])["steady_window"]
    assert ok and "WARN" in detail and "1.10%" in detail and rec()["config_key"] in detail
    ok, detail = res([rec() | {"window_prefix_cache_hit_rate": 0.05}])["steady_window"]
    assert ok and "WARN" in detail
    ok, detail = res([rec() | {"window_prefix_cache_hit_rate": 0.01}])["steady_window"]
    assert ok and "WARN" not in detail


def test_steady_gate_passes_at_or_below_1pct_and_none_with_note():
    assert res([rec() | {"window_prefix_cache_hit_rate": 0.01}])["steady_window"][0]
    ok, detail = res([rec() | {"window_prefix_cache_hit_rate": None}])["steady_window"]
    assert ok and "prefix" in detail.lower()


# --- load command ------------------------------------------------------------------------

REALISTIC = Config(block="realistic", max_num_seqs=64, input_len=None, output_len=4096,
                   dataset="lm-arena-chat")


def _pairs(cmd):
    return [list(p) for p in zip(cmd, cmd[1:])]


def test_realistic_caps_num_prompts_at_file_lines_and_no_oversample(tmp_path):
    p = tmp_path / "arena.jsonl"
    p.write_text("".join('{"prompt": "x%d"}\n' % i for i in range(1000)) + "\n")
    cmd = build_bench_cmd(REALISTIC, "m", "http://x", 5000, tmp_path / "r.json", str(p))
    assert ["--num-prompts", "1000"] in _pairs(cmd)
    assert "--no-oversample" in cmd
    small = build_bench_cmd(REALISTIC, "m", "http://x", 192, tmp_path / "r.json", str(p))
    assert ["--num-prompts", "192"] in _pairs(small)


def test_random_config_has_no_oversample_flag_or_cap():
    c = Config(block="batch", max_num_seqs=64, input_len=1024, output_len=512, dataset="random")
    cmd = build_bench_cmd(c, "m", "http://x", 5000, Path("r.json"), None)
    assert "--no-oversample" not in cmd and ["--num-prompts", "5000"] in _pairs(cmd)


# --- reset_prefix_cache --------------------------------------------------------------------

class Resp:
    def __init__(self, status=200, body=None):
        self.status_code, self._body = status, body if body is not None else {"success": True}

    def json(self):
        return self._body


def test_reset_posts_and_requires_200_and_success():
    calls = []

    def post(url, timeout=None):
        calls.append(url)
        return Resp()

    reset_prefix_cache("http://h:1", post=post, sleep=lambda s: None)
    assert calls == ["http://h:1/reset_prefix_cache"]


@pytest.mark.parametrize("resp", [Resp(404), Resp(500), Resp(200, {"success": False})])
def test_reset_raises_on_bad_response(resp):
    with pytest.raises(RuntimeError, match="reset_prefix_cache"):
        reset_prefix_cache("http://h:1", post=lambda url, timeout=None: resp, sleep=lambda s: None)


def test_reset_raises_on_connection_error():
    def post(url, timeout=None):
        raise ConnectionError("boom")

    with pytest.raises(RuntimeError, match="reset_prefix_cache"):
        reset_prefix_cache("http://h:1", post=post, sleep=lambda s: None)


def test_reset_retries_success_false_then_succeeds():
    seq = iter([Resp(200, {"success": False}), Resp()])
    reset_prefix_cache("http://h:1", post=lambda url, timeout=None: next(seq), sleep=lambda s: None)


# --- orchestrator ----------------------------------------------------------------------------

def _run(tmp_path, monkeypatch, cs, reset_fn, load=None):
    load = load or Load()
    FakeServer.instances = []
    EVENTS.clear()
    monkeypatch.setattr(o, "expand_grid", lambda s: [(c, None) for c in cs])
    monkeypatch.setattr(o, "probe", lambda env=None, get=None: {})
    path = run_sweep(
        make_sweep(), tmp_path, reader=FakeReader(),
        server_factory=lambda *a: FakeServer(*a), load_fn=load, calibrate_fn=load.calibrate,
        poller_factory=FakePoller, cc_factory=FakeCC, sleep=lambda s: None, clock=Clock(),
        timings=TINY, sampler_factory=lambda r: FakeSampler(), env={},
        reset_cache_fn=reset_fn,
    )
    return path, load


def test_reset_once_before_each_measured_load_only(tmp_path, monkeypatch):
    cs = [cfg(8), cfg(8, in_len=256)]

    def reset(url):
        EVENTS.append("reset")

    _run(tmp_path, monkeypatch, cs, reset)
    # warm-up: cal, load (+ padding loads); then per config: cal, reset, load
    assert EVENTS.count("reset") == 2
    first_reset = EVENTS.index("reset")
    assert "cal" in EVENTS[:first_reset] and "load" in EVENTS[:first_reset]  # warm-up happened first
    for i, e in enumerate(EVENTS):
        if e == "reset":
            assert EVENTS[i - 1] == "cal" and EVENTS[i + 1] in ("poll", "cc", "load")
    # the measured load follows each reset; nothing resets between calibration and warm-up
    assert EVENTS[first_reset - 1] == "cal"


def test_reset_failure_fails_only_that_config(tmp_path, monkeypatch):
    cs = [cfg(8), cfg(8, in_len=256), cfg(8, in_len=512)]
    n = {"i": 0}

    def reset(url):
        n["i"] += 1
        if n["i"] == 2:
            raise RuntimeError("reset_prefix_cache failed: HTTP 404")

    path, load = _run(tmp_path, monkeypatch, cs, reset)
    ls = lines(path)
    assert [l["status"] for l in ls[:3]] == ["ok", "failed", "ok"]
    assert "reset_prefix_cache" in ls[1]["error"]
    assert cs[1].key not in load.calls[2:3]  # the failed config never ran its measured load
