import json

import pytest

from energy_benchmark.vllm_runner.config import Config, ModelSpec, Sweep
from energy_benchmark.vllm_runner.load import RequestResult
from energy_benchmark.vllm_runner.record import (
    SCHEMA_REF, append_record, build_record, completed_keys, failed_record, skipped_record,
)
from energy_benchmark.vllm_runner.steady import MetricsSample, Window

CTX = dict(run_id="r1", vllm_version="0.33", image_digest="sha256:x", location="se",
           facility="f", codecarbon={}, t_start=0.0, t_end=100.0)


def sweep():
    m = ModelSpec(model_id="m/x", revision="abc", architecture="dense", total_params_b=8,
                  active_params_b=8, weight_precision="bf16", max_model_len=8192)
    return Sweep(name="s", model=m, gpu="H100", gpu_count=1, expected_gpu="H100",
                 vllm_args=["--tensor-parallel-size", "2"], blocks=["batch"])


def cfg(block="batch"):
    return Config(block=block, max_num_seqs=64, input_len=1024, output_len=512,
                  dataset="random", repeat_idx=0)


def samples(running=64.0):
    return [MetricsSample(t=t, running=running, waiting=1, kv_usage=0.5,
                          prompt_tokens_total=t * 100.0,
                          generation_tokens_total=1000 + (t - 10) * 500.0)
            for t in range(0, 101, 1)]


def reqs():
    return [RequestResult(1024, 512, 0.1, [0.01, 0.02], 1.0, True),
            RequestResult(1024, 512, 0.2, [0.03], 1.0, True),
            RequestResult(1024, 0, 0.0, [], 0.0, False)]


def build(c=None, s=None, w=Window(10, 70, True)):
    return build_record(sweep=sweep(), cfg=c or cfg(), window=w, energy_j=6000.0,
                        energy_source="nvml", whole_run_energy_j=10000.0, avg_power_w=100.0,
                        idle_power_w_per_gpu=80.0, samples=s or samples(), requests=reqs(),
                        run_ctx=CTX)


def test_energy_per_token_window_delta():
    r = build()
    assert r["energy_per_token_joules"] == pytest.approx(6000 / 30000)
    assert r["steady_state_duration_seconds"] == 60 and r["is_stable"] is True
    assert r["status"] == "ok" and r["tensor_parallel"] == 2 and r["data_parallel"] == 1


def test_idle_subtracted():
    assert build()["energy_per_token_joules_idle_subtracted"] == pytest.approx(1200 / 30000)


def test_prefill_per_input_token():
    r = build(c=cfg("prefill"))
    assert r["energy_per_input_token_joules"] == pytest.approx(6000 / (60 * 100))
    assert build()["energy_per_input_token_joules"] is None


def test_kv_limited():
    r = build(s=samples(40.0))
    assert r["kv_limited"] is True and r["avg_batch_size"] == pytest.approx(40)
    assert build()["kv_limited"] is False


def test_requests_and_latency():
    r = build()
    assert r["completed_requests"] == 2 and r["total_output_tokens"] == 1024
    assert r["avg_output_len"] == 512 and r["prompt_tokens_client_ours"] == 2048
    assert r["median_itl_ms"] == pytest.approx(20.0)
    assert r["ttft_ms"]["mean"] == pytest.approx(150.0)
    assert r["energy_per_request_joules_whole_run_ours"] == 5000
    assert r["request_throughput_whole_run_req_per_sec_ours"] == pytest.approx(0.02)
    assert r["output_throughput_tokens_per_sec"] == pytest.approx(500)


def test_required_fields_present():
    r = build()
    for k in ["model_id", "architecture", "total_params_billions", "activated_params_billions",
              "weight_precision", "gpu_model", "num_gpus", "max_num_seqs", "tensor_parallel",
              "expert_parallel", "data_parallel", "steady_state_energy_joules",
              "steady_state_duration_seconds", "energy_per_token_joules",
              "energy_per_request_joules", "avg_power_watts", "output_throughput_tokens_per_sec",
              "request_throughput_req_per_sec", "total_output_tokens", "completed_requests",
              "avg_output_len", "prompt_tokens", "mean_itl_ms", "median_itl_ms", "p90_itl_ms",
              "p95_itl_ms", "p99_itl_ms", "avg_batch_size", "prefix_cache_hits", "is_stable",
              "run_id", "config_key", "config_block", "input_len", "output_len", "repeat_idx",
              "model_revision", "vllm_version", "image_digest", "vllm_args",
              "idle_power_watts_loaded", "whole_run_energy_joules", "ttft_ms", "codecarbon",
              "location", "facility", "energy_source", "schema_ref", "status",
              "ecologits_estimate", "window_prompt_tokens", "window_output_tokens"]:
        assert k in r
    assert r["schema_ref"] == SCHEMA_REF
    json.dumps(r)


def test_failed_skipped_and_completed_keys(tmp_path):
    p = tmp_path / "o.jsonl"
    assert completed_keys(p) == set()
    f = failed_record(sweep(), cfg(), "boom", CTX)
    assert f["status"] == "failed" and f["error"] == "boom" and "energy_per_token_joules" not in f
    c2 = Config(block="batch", max_num_seqs=8, input_len=1024, output_len=512, dataset="random")
    append_record(p, f)
    append_record(p, build(c=c2))
    append_record(p, skipped_record(sweep(), cfg("input"), "too long", CTX))
    keys = completed_keys(p)
    assert c2.key in keys and cfg("input").key in keys and cfg().key not in keys
    assert skipped_record(sweep(), cfg(), "r", CTX)["skip_reason"] == "r"


def test_completed_keys_latest_record_wins(tmp_path):
    p = tmp_path / "o.jsonl"
    append_record(p, build())
    assert cfg().key in completed_keys(p)
    append_record(p, failed_record(sweep(), cfg(), "redo failed", CTX))
    assert cfg().key not in completed_keys(p)  # latest is failed -> retried on resume
    append_record(p, build())
    assert cfg().key in completed_keys(p)


def test_interpolates_non_aligned_window_edges():
    r = build(w=Window(10.5, 70.25, True))
    # counter is 500 tok/s: 59.75 s -> 29875 tokens, not the sample-aligned 30000
    assert r["output_throughput_tokens_per_sec"] == pytest.approx(500.0)
    assert r["energy_per_token_joules"] == pytest.approx(6000 / 29875)
    assert r["steady_state_duration_seconds"] == pytest.approx(59.75)


def test_interpolation_between_sparse_samples():
    s = [MetricsSample(0, 64, 1, 0.5, 0.0, 0.0), MetricsSample(10, 64, 1, 0.5, 0.0, 1000.0)]
    r = build(s=s, w=Window(2.5, 7.5, True))
    assert r["energy_per_token_joules"] == pytest.approx(6000 / 500)


def test_window_clamps_to_first_and_last_sample():
    r = build(w=Window(-5.0, 200.0, True))
    # first sample t=0 -> -4000, last t=100 -> 46000
    assert r["energy_per_token_joules"] == pytest.approx(6000 / 50000)


def test_vllm_env_recorded():
    assert build()["vllm_env"] == {}
    sw = sweep()
    sw.vllm_env = {"VLLM_ENGINE_READY_TIMEOUT_S": "3600"}
    r = build_record(sweep=sw, cfg=cfg(), window=Window(10, 70, True), energy_j=6000.0,
                     energy_source="nvml", whole_run_energy_j=10000.0, avg_power_w=100.0,
                     idle_power_w_per_gpu=80.0, samples=samples(), requests=reqs(), run_ctx=CTX)
    assert r["vllm_env"] == {"VLLM_ENGINE_READY_TIMEOUT_S": "3600"}


def test_empty_samples_raises_value_error():
    with pytest.raises(ValueError, match="no metrics samples"):
        build_record(sweep=sweep(), cfg=cfg(), window=Window(0, 1, True), energy_j=1.0,
                     energy_source="nvml", whole_run_energy_j=1.0, avg_power_w=1.0,
                     idle_power_w_per_gpu=0.0, samples=[], requests=reqs(), run_ctx=CTX)
