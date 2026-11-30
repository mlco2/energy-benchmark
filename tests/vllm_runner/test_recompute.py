import json

import pytest

from energy_benchmark.vllm_runner.recompute import recompute_records


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def raw(tmp_path):
    key = "batch-b64-i1024-o512-r0"
    raw = tmp_path / "raw"
    raw.mkdir()
    metrics = []
    for t in range(0, 61):
        dip = t in (20, 40)
        metrics.append({
            "t": float(t), "running": 32.0 if dip else 64.0, "waiting": 5.0 if dip else 3.0,
            "kv_usage": 0.1, "prompt_tokens_total": 1000.0 * t,
            "generation_tokens_total": 100.0 * t,
        })
    metrics.append({"t": 61.0, "running": 0.0, "waiting": 0.0, "kv_usage": 0.0,
                    "prompt_tokens_total": 61000.0, "generation_tokens_total": 6100.0})
    # 1 GPU at 200 W flat: energy_mj grows 200_000 mJ per second
    energy = [{"t": t / 10, "energy_mj": [int(200_000 * t / 10)], "power_w": [200.0]}
              for t in range(-10, 650)]
    _write(raw / f"{key}-metrics.jsonl", metrics)
    _write(raw / f"{key}-energy.jsonl", [e for e in energy if e["t"] >= 0] or energy)
    old = {
        "status": "ok", "config_key": key, "config_block": "batch", "max_num_seqs": 64,
        "run_id": "RID", "num_gpus": 1, "idle_power_watts_loaded": 100.0,
        "avg_output_len": 10.0, "is_stable": False, "steady_state_duration_seconds": 5.0,
        "whole_run_energy_joules": 123.0, "codecarbon": {"gpu_energy_J": 1.0},
        "sizing": {"num_prompts": 160, "sizing_reason": "wave_floor"},
    }
    rec = tmp_path / "records.jsonl"
    _write(rec, [old, {"status": "end_idle", "idle_power_watts_end": 99.0}])
    return rec, raw, tmp_path / "out.jsonl"


def test_recompute_rebuilds_window_fields_and_keeps_rest(raw):
    rec, rawdir, out = raw
    assert recompute_records(rec, rawdir, out) == out
    lines = [json.loads(l) for l in out.read_text().splitlines()]
    r = lines[0]
    assert r["is_stable"] is True
    assert r["steady_state_duration_seconds"] == 60.0  # dips at 20, 40 bridged, window 0..60
    assert r["steady_state_energy_joules"] == pytest.approx(200.0 * 60.0)
    assert r["energy_per_token_joules"] == pytest.approx(200.0 * 60 / 6000)  # 2 J/token
    assert r["energy_per_token_joules_idle_subtracted"] == pytest.approx((12000 - 6000) / 6000)
    assert r["avg_power_watts"] == pytest.approx(200.0)
    assert r["output_throughput_tokens_per_sec"] == pytest.approx(100.0)
    assert r["energy_per_request_joules"] == pytest.approx(2.0 * 10)
    assert r["avg_batch_size"] == pytest.approx((59 * 64 + 2 * 32) / 61)
    assert r["whole_run_energy_joules"] == 123.0
    assert r["codecarbon"] == {"gpu_energy_J": 1.0}
    assert r["sizing"] == {"num_prompts": 160, "sizing_reason": "wave_floor"}
    assert r["recomputed"] == {"rule": "R11 max_gap_samples=2", "from": "RID"}
    assert lines[1]["status"] == "end_idle"


def test_recompute_uses_prefill_flag_for_o1_records(raw):
    rec, rawdir, out = raw
    key = "batch-b64-i1024-o512-r0"
    rows = [json.loads(l) for l in (rawdir / f"{key}-metrics.jsonl").read_text().splitlines()]
    for r in rows:
        r["running"], r["waiting"] = 5.0, 87.0
    _write(rawdir / f"{key}-metrics.jsonl", rows)

    def stable(output_len):
        recs = [json.loads(l) for l in rec.read_text().splitlines()]
        recs[0]["output_len"] = output_len
        _write(rec, recs)
        recompute_records(rec, rawdir, out)
        return json.loads(out.read_text().splitlines()[0])["is_stable"]

    assert stable(1) is True
    assert stable(512) is False


def test_recompute_equals_live_record_window_fields(tmp_path):
    from energy_benchmark.vllm_runner.energy import EnergySampler
    from tests.vllm_runner.test_orchestrator import FakeSampler, Load, cfg, lines, run

    rows = [{"t": 800 + i / 2, "energy_mj": [int(150_000 * i / 2 + 7 * i * i)],
             "power_w": [150.0]} for i in range(0, 900)]

    class RealSampler(FakeSampler):
        def rows(self):
            return rows

        def energy_j(self, t0, t1):
            return EnergySampler.from_rows(rows).energy_j(t0, t1)

        def avg_power_w(self, t0, t1):
            return EnergySampler.from_rows(rows).avg_power_w(t0, t1)

    class JumpClock:
        t = 900.0

        def __call__(self):
            self.t += 1.0
            return self.t

    clock = JumpClock()

    class JumpLoad(Load):
        # Place each measured run around the fake poller's window (t=1000..1099).
        def calibrate(self, c, model_id, base_url, out_dir, prompts_path=None):
            if out_dir.name != "warmup":
                clock.t = 900.0
            return super().calibrate(c, model_id, base_url, out_dir, prompts_path)

        def __call__(self, c, model_id, base_url, out_dir, n, prompts_path=None):
            if out_dir.name != "warmup":
                clock.t = 1150.0
            return super().__call__(c, model_id, base_url, out_dir, n, prompts_path)

    cs = [cfg(8), cfg(8, in_len=256)]
    path, _, _ = run(tmp_path, cs, load=JumpLoad(), sampler=RealSampler(), clock=clock)
    live = [r for r in lines(path) if r["status"] == "ok"]
    assert len(live) == 2
    out = recompute_records(path, path.parent / "raw", tmp_path / "re.jsonl")
    again = [json.loads(l) for l in out.read_text().splitlines() if '"ok"' in l]
    fields = [
        "steady_state_energy_joules", "steady_state_duration_seconds", "is_stable", "kv_limited",
        "energy_per_token_joules", "energy_per_token_joules_idle_subtracted",
        "energy_per_input_token_joules", "energy_per_request_joules", "avg_power_watts",
        "output_throughput_tokens_per_sec", "request_throughput_req_per_sec",
        "avg_batch_size", "energy_source", "window_prompt_tokens", "window_output_tokens",
        "window_prefix_cache_hit_rate",
    ]
    for a, b in zip(live, again):
        for f in fields:
            if a[f] is None:
                assert b[f] is None, f
            else:
                assert b[f] == pytest.approx(a[f]), f
        assert b["recomputed"]["from"] == a["run_id"]
