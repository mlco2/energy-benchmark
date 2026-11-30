import threading
from pathlib import Path

import pytest

from energy_benchmark.vllm_runner.metrics import MetricsPoller, parse_metrics

FIX = Path(__file__).parent / "fixtures"


def fixture(name):
    return (FIX / name).read_text()


def test_parses_new_kv_name():
    s = parse_metrics(fixture("metrics_kv_new.txt"), 1.0)
    assert s.kv_usage == pytest.approx(0.42)
    assert (s.t, s.running, s.waiting) == (1.0, 7.0, 3.0)
    assert s.prompt_tokens_total == 1234.0
    assert s.generation_tokens_total == 5678.0


def test_parses_old_kv_name():
    assert parse_metrics(fixture("metrics_kv_old.txt"), 1.0).kv_usage == pytest.approx(0.42)


def test_missing_kv_is_none():
    s = parse_metrics('vllm:num_requests_running{model_name="m"} 3\n', 0)
    assert s.kv_usage is None
    assert s.running == 3 and s.waiting == 0 and s.generation_tokens_total == 0


def test_sums_across_label_sets():
    text = (
        'vllm:generation_tokens_total{model_name="a"} 10\n'
        'vllm:generation_tokens_total{model_name="b"} 5\n'
    )
    assert parse_metrics(text, 0).generation_tokens_total == 15


def test_poller_survives_http_error():
    calls = {"n": 0}
    done = threading.Event()
    body = fixture("metrics_kv_new.txt")

    class Resp:
        text = body

        def raise_for_status(self):
            pass

    def fake_get(url, timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        if calls["n"] >= 4:
            done.set()
        return Resp()

    p = MetricsPoller("http://x/metrics", hz=200, get=fake_get)
    p.start()
    assert done.wait(5)
    p.stop()
    out = p.samples()
    assert len(out) >= 3
    assert [s.t for s in out] == sorted(s.t for s in out)
    assert out is not p.samples()


def test_parses_real_captured_metrics():
    # Captured from a real vLLM 0.33.0 server on Modal (closes ruling R1).
    s = parse_metrics(fixture("metrics_real.txt"), 1.0)
    assert s.prompt_tokens_total == 2560.0  # not polluted by prompt_tokens_by_source_total
    assert s.generation_tokens_total == 1280.0
    assert s.kv_usage == 0.0 and s.running == 0.0 and s.waiting == 0.0
