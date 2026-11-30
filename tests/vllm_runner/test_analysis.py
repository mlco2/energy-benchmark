import math

import pytest

from energy_benchmark.vllm_runner.analysis import (
    ecologits_gpu_energy_wh, fit_ecologits_form, fit_prefill, missing_models,
    summarize,
)


def test_ecologits_gpu_energy_matches_stock_formula():
    expected = 1000 * (1.1665e-6 * math.exp(-0.011206 * 64) * 2.45 + 4.0529e-5)
    assert ecologits_gpu_energy_wh(2.45, 1000, 1) == pytest.approx(expected, rel=1e-3)
    assert ecologits_gpu_energy_wh(2.45, 1000, 2) == pytest.approx(2 * expected, rel=1e-3)


def rec(**kw):
    base = {
        "status": "ok", "is_stable": True, "model_id": "m/a", "config_block": "batch",
        "max_num_seqs": 64, "num_gpus": 1, "activated_params_billions": 2.45,
        "total_params_billions": 24.0, "architecture": "moe", "input_len": 1024,
        "output_len": 512, "steady_state_energy_joules": 3600.0,
        "steady_state_duration_seconds": 10.0, "energy_per_token_joules": 0.36,
        "avg_batch_size": 60.0, "window_output_tokens": 10000.0,
        "window_prompt_tokens": 20000.0,
    }
    base.update(kw)
    return base


def test_summary_excludes_unstable_and_failed():
    rows = summarize([rec(), rec(is_stable=False), {"status": "failed"}, {"status": "end_idle"}])
    assert len(rows) == 1
    r = rows[0]
    assert r["measured_over_ecologits"] == pytest.approx(
        1.0 / ecologits_gpu_energy_wh(2.45, 10000, 1))
    assert r["comparable"] is True


def test_summary_latest_record_wins_and_repeats_kept():
    old = rec(config_key="k-r0", energy_per_token_joules=0.36)
    new = rec(config_key="k-r0", energy_per_token_joules=0.5)
    other = rec(config_key="k-r1")
    rows = summarize([old, other, new])
    assert sorted(r["energy_per_token_joules"] for r in rows) == [0.36, 0.5]
    assert len(rows) == 2  # k-r0 (latest) and k-r1


def test_latest_by_key_semantics():
    from energy_benchmark.vllm_runner.record import latest_by_key

    recs = [
        {"status": "ok", "model_id": "m", "config_key": "a", "v": 1},
        {"status": "end_idle", "v": 1},
        {"status": "ok", "model_id": "m", "config_key": "b", "v": 1},
        {"status": "ok", "model_id": "m", "config_key": "a", "v": 2},
        {"status": "end_idle", "v": 2},
        {"status": "ok", "model_id": "m2", "config_key": "a", "v": 9},
    ]
    out = latest_by_key(recs)
    assert [(r.get("model_id"), r.get("config_key"), r["v"]) for r in out] == [
        ("m", "b", 1), ("m", "a", 2), (None, None, 2), ("m2", "a", 9)]
    distinct = [{"status": "ok", "config_key": f"x-r{i}"} for i in range(3)]
    assert len(latest_by_key(distinct)) == 3


def test_like_for_like_only_b64():
    rows = summarize([rec(max_num_seqs=64), rec(max_num_seqs=8), rec(config_block="prefill")])
    assert [r["like_for_like"] for r in rows] == [True, False, True]
    assert [r["comparable"] for r in rows] == [True, True, False]


def test_summary_derives_output_tokens_when_missing():
    r = rec()
    del r["window_output_tokens"]
    assert summarize([r])[0]["window_output_tokens"] == pytest.approx(10000.0)


def _synth(models, alpha=2e-6, beta=-0.01, gamma=3e-5):
    rows = []
    for P in models:
        for B in (1, 8, 32, 64, 128, 256):
            w = alpha * math.exp(beta * B) * P + gamma
            rows.append(rec(activated_params_billions=P, max_num_seqs=B, avg_batch_size=B,
                            energy_per_token_joules=w * 3600, model_id=f"m/{P}"))
    return rows


def test_fit_recovers_known_parameters():
    f = fit_ecologits_form(_synth([1.0, 3.0, 8.0, 20.0]))
    assert f["identifiable"] is True
    assert f["alpha"] == pytest.approx(2e-6, rel=0.05)
    assert f["beta"] == pytest.approx(-0.01, rel=0.05)
    assert f["gamma"] == pytest.approx(3e-5, rel=0.05)


def test_fit_single_model_not_identifiable_but_reported():
    f = fit_ecologits_form(_synth([2.45]))
    assert f["identifiable"] is False and f["reason"] and f["single_model"] is True
    assert "alpha_eff" in f and f["n"] == 6


def test_fit_too_few_rows():
    f = fit_ecologits_form(_synth([2.45])[:2])
    assert f["identifiable"] is False and f["n"] == 2


def _pf_rows(a, b, c):
    rows = []
    data = [("input", 3e5, 1e3, 20), ("input", 2e5, 2e3, 50), ("output", 2e4, 2e5, 30),
            ("output", 1e4, 3e5, 90), ("batch", 1e5, 1e5, 60), ("batch", 2e5, 5e4, 15)]
    for blk, ti, to, d in data:
        rows.append(rec(config_block=blk, window_prompt_tokens=ti, window_output_tokens=to,
                        steady_state_duration_seconds=d,
                        steady_state_energy_joules=a * ti + b * to + c * d))
    return rows


def test_fit_prefill_recovers_coefficients():
    a, b, c = 2e-3, 5e-2, 150.0
    rows = _pf_rows(a, b, c)
    rows.append(rec(config_block="prefill", window_prompt_tokens=1e5, window_output_tokens=1.0,
                    steady_state_duration_seconds=10, steady_state_energy_joules=1e9,
                    energy_per_input_token_joules=0.5))
    f = fit_prefill(rows)
    assert f["a"] == pytest.approx(a, rel=1e-3) and f["b"] == pytest.approx(b, rel=1e-3)
    assert f["c"] == pytest.approx(c, rel=1e-3) and f["n"] == 6
    assert f["identifiable"] is True
    assert f["median_j_per_input_token_prefill_block"] == 0.5


def test_fit_prefill_batch_only_not_identifiable():
    rows = [rec(window_prompt_tokens=ti, window_output_tokens=ti / 2,
                steady_state_duration_seconds=d,
                steady_state_energy_joules=1000 + 0.1 * ti + d)
            for ti, d in [(1e5, 80), (5e5, 88), (6e5, 89), (1.3e6, 76)]]
    f = fit_prefill(rows)
    assert f["identifiable"] is False and f["reason"] and "a" in f


def test_fit_prefill_underdetermined():
    f = fit_prefill([rec()])
    assert f["identifiable"] is False
    assert f["median_j_per_input_token_prefill_block"] is None


def test_missing_models():
    ms = missing_models([rec(model_id="LiquidAI/LFM2.5-24B-A2B"),
                         rec(model_id="databricks/dolly-v1-6b")])
    assert [m["name"] for m in ms] == ["LiquidAI/LFM2.5-24B-A2B"]
    m = ms[0]
    assert m["provider"] == "huggingface_hub" and m["warnings"] is None
    assert m["architecture"] == {"type": "moe", "parameters": {"total": 24.0, "active": 2.45}}
