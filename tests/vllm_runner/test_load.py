"""Tests for the vllm bench serve load client.

Flag names verified against vLLM v0.33.0 source (no image available locally):
  vllm/benchmarks/serve.py: --backend (L1647, choices "openai" -> completions,
    "openai-chat" -> chat), --base-url (L1654), --endpoint (L1663, default
    /v1/completions; url = base_url + endpoint, L2098), --max-concurrency (L1678),
    --model (L1692), --request-rate (L1745), --save-result (L1791),
    --save-detailed (L1796), --result-dir (L1815), --result-filename (L1822),
    --ignore-eos (L1831).
  vllm/benchmarks/datasets/datasets.py: --seed (L1585), --num-prompts (L1587),
    --dataset-name (L1593, "random" | "custom"), --dataset-path (L1619),
    --skip-chat-template (L1630), --custom-output-len (L1648),
    --random-input-len (L1888), --random-output-len (L1894).
Detailed JSON (--save-detailed) schema: serve.py L1318-1340: input_lens,
  output_lens, ttfts, itls (list of lists), latencies, start_times,
  generated_texts, errors ("" on success), plus scalar "duration" (L1320).
  There is no per-request success list.
Fixture bench_detailed.json is hand-written with that structure.
"""

import json
import subprocess
from pathlib import Path

import pytest

from energy_benchmark.vllm_runner.config import Config
from energy_benchmark.vllm_runner.load import (
    build_bench_cmd,
    Calibration,
    calibrate,
    compute_t_req,
    run_sized,
    parse_bench_result,
    run_load,
    size_requests,
    size_requests_floored,
)

FIX = Path(__file__).parent / "fixtures"


def pairs(cmd):
    return [list(p) for p in zip(cmd, cmd[1:])]


BATCH = Config(block="batch", max_num_seqs=64, input_len=1024, output_len=512, dataset="random")
REALISTIC = Config(
    block="realistic", max_num_seqs=64, input_len=None, output_len=4096, dataset="lm-arena-chat"
)


def test_random_cmd_for_batch_config():
    cmd = build_bench_cmd(BATCH, "m", "http://127.0.0.1:8000", 500, Path("r.json"), None)
    assert ["--random-input-len", "1024"] in pairs(cmd)
    assert ["--random-output-len", "512"] in pairs(cmd)
    assert "--ignore-eos" in cmd
    assert ["--max-concurrency", "96"] in pairs(cmd)
    assert ["--num-prompts", "500"] in pairs(cmd)
    assert ["--backend", "openai"] in pairs(cmd)
    assert ["--endpoint", "/v1/completions"] in pairs(cmd)
    assert ["--base-url", "http://127.0.0.1:8000"] in pairs(cmd)
    assert ["--dataset-name", "random"] in pairs(cmd)
    assert ["--request-rate", "inf"] in pairs(cmd)
    assert ["--seed", "0"] in pairs(cmd)
    assert ["--model", "m"] in pairs(cmd)
    assert "--save-result" in cmd and "--save-detailed" in cmd
    assert ["--result-dir", "."] in pairs(cmd)
    assert ["--result-filename", "r.json"] in pairs(cmd)


def test_realistic_uses_chat_backend_and_no_ignore_eos(tmp_path):
    prompts = tmp_path / "arena.jsonl"
    prompts.write_text('{"prompt": "a"}\n' * 400)
    cmd = build_bench_cmd(
        REALISTIC, "m", "http://127.0.0.1:8000", 300, Path("out/r.json"), str(prompts)
    )
    assert ["--backend", "openai-chat"] in pairs(cmd)
    assert ["--endpoint", "/v1/chat/completions"] in pairs(cmd)
    assert "--ignore-eos" not in cmd
    assert ["--dataset-name", "custom"] in pairs(cmd)
    assert ["--dataset-path", str(prompts)] in pairs(cmd)
    assert ["--custom-output-len", "4096"] in pairs(cmd)
    assert "--skip-chat-template" in cmd
    assert "--random-input-len" not in cmd
    assert ["--result-dir", "out"] in pairs(cmd)
    assert ["--result-filename", "r.json"] in pairs(cmd)


def test_realistic_requires_prompts_path():
    with pytest.raises(ValueError):
        build_bench_cmd(REALISTIC, "m", "http://x", 10, Path("r.json"), None)


def test_size_requests_targets_90s():
    assert size_requests(calib_n=192, calib_s=12.0) == 1440


def test_size_requests_capped():
    assert size_requests(10, 0.01) == 20000


def test_parse_detailed_result():
    rr = parse_bench_result(FIX / "bench_detailed.json")
    assert len(rr) == 3
    assert rr[0].input_len == 1024 and rr[0].output_len == 8
    assert rr[0].ttft_s == 0.25 and len(rr[0].itl_s) == 7 and rr[0].latency_s == 0.95
    assert rr[0].success and rr[1].success
    assert not rr[2].success


def test_run_load_calibrates_then_sizes(tmp_path):
    calls = []

    def runner(cmd, **kw):
        calls.append(cmd)
        p = dict(pairs(cmd))
        out = Path(p["--result-dir"]) / p["--result-filename"]
        out.write_text((FIX / "bench_detailed.json").read_text())
        return subprocess.CompletedProcess(cmd, 0, "", "")

    res = run_load(BATCH, "m", "http://127.0.0.1:8000", tmp_path, runner=runner)
    assert len(calls) == 2
    assert ["--num-prompts", "192"] in pairs(calls[0])
    # fixture duration is 4.0 s for 192 prompts -> ceil(192 * 90 / 4.0)
    # t_req from fixture = median(0.95, 1.1) = 1.025 s -> floor ceil(96 + 64 * 90/1.025) = 5716
    assert ["--num-prompts", "5716"] in pairs(calls[1])
    assert (tmp_path / f"{BATCH.key}-calib.json").exists()
    assert (tmp_path / f"{BATCH.key}.json").exists()
    assert len(res) == 3
    assert json.loads((tmp_path / f"{BATCH.key}.json").read_text())["completed"] == 2


def test_run_load_raises_on_nonzero(tmp_path):
    def runner(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, "", "boom: bad flag")

    with pytest.raises(RuntimeError, match="boom: bad flag"):
        run_load(BATCH, "m", "http://x", tmp_path, runner=runner)


def test_calibrate_and_run_sized_are_separate_steps(tmp_path):
    calls = []

    def runner(cmd, **kw):
        calls.append(cmd)
        p = dict(pairs(cmd))
        (Path(p["--result-dir"]) / p["--result-filename"]).write_text(
            (FIX / "bench_detailed.json").read_text())
        return subprocess.CompletedProcess(cmd, 0, "", "")

    cal = calibrate(BATCH, "m", "http://x", tmp_path, runner=runner)
    assert isinstance(cal, Calibration)
    assert cal.num_prompts == 5716 and len(calls) == 1
    assert cal.sizing_reason == "wave_floor" and cal.t_req_source == "per_request"
    assert cal.calib_n == 192 and cal.calib_s == 4.0 and cal.t_req_s == pytest.approx(1.025)
    res = run_sized(BATCH, "m", "http://x", tmp_path, cal.num_prompts, runner=runner)
    assert len(calls) == 2 and ["--num-prompts", "5716"] in pairs(calls[1]) and len(res) == 3


def test_parse_real_captured_detailed_result():
    # Captured from a real `vllm bench serve --save-detailed` on Modal (closes ruling R2).
    rr = parse_bench_result(FIX / "bench_detailed_real.json")
    assert len(rr) == 20 and all(r.success for r in rr)
    assert rr[0].input_len == 128 and rr[0].output_len == 64
    assert len(rr[0].itl_s) == 63 and 0 < rr[0].ttft_s < rr[0].latency_s


def test_floored_worked_example_wave_floor():
    # Qwen3.8-27B B=64 o4096: T_req 160 s, calib 192 prompts in 480 s -> rate gives 36
    n, why = size_requests_floored(192, 480.0, 160.0, concurrency=96, max_num_seqs=64)
    assert (n, why) == (160, "wave_floor")  # ceil(96 + 64 * max(1, 90/160))


def test_floored_short_output_keeps_rate():
    n, why = size_requests_floored(192, 2.0, 5.0, concurrency=96, max_num_seqs=64)
    assert (n, why) == (size_requests(192, 2.0), "rate") and n == 8640


def test_floored_cap_applies():
    n, _ = size_requests_floored(10, 0.01, 1.0, concurrency=96, max_num_seqs=64, cap=500)
    assert n == 500


def _write_bench(path, ttfts, itls, errors, ol):
    path.write_text(json.dumps({
        "duration": 10.0, "input_lens": [8] * len(ttfts), "output_lens": ol,
        "ttfts": ttfts, "itls": itls, "latencies": [1.0] * len(ttfts), "errors": errors,
    }))


def test_t_req_median_excludes_failed(tmp_path):
    p = tmp_path / "b.json"
    _write_bench(p, [1.0, 2.0, 3.0, 99.0], [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [500.0]],
                 ["", "", "", "boom"], [3, 3, 3, 2])
    # totals 3, 6, 9 (failed 599 excluded) -> median 6
    t, src = compute_t_req(p, calib_n=4, calib_s=10.0, concurrency=96)
    assert t == 6.0 and src == "per_request"


def test_t_req_fallback_without_per_request_data(tmp_path):
    p = tmp_path / "b.json"
    _write_bench(p, [], [], [], [])
    t, src = compute_t_req(p, calib_n=192, calib_s=480.0, concurrency=96)
    assert t == pytest.approx(480.0 * 96 / 192) and src == "fallback"
    t, src = compute_t_req(tmp_path / "missing.json", 192, 480.0, 96)
    assert src == "fallback" and t == pytest.approx(240.0)


def test_t_req_fallback_when_all_failed(tmp_path):
    p = tmp_path / "b.json"
    _write_bench(p, [1.0], [[1.0]], ["boom"], [0])
    assert compute_t_req(p, 192, 480.0, 96)[1] == "fallback"


def test_calibrate_realistic_cap_wins_over_floor(tmp_path):
    prompts = tmp_path / "p.jsonl"
    prompts.write_text("".join('{"prompt": "x"}\n' for _ in range(100)))

    def runner(cmd, **kw):
        p = dict(pairs(cmd))
        (Path(p["--result-dir"]) / p["--result-filename"]).write_text(
            (FIX / "bench_detailed.json").read_text())
        return subprocess.CompletedProcess(cmd, 0, "", "")

    cal = calibrate(REALISTIC, "m", "http://x", tmp_path, str(prompts), runner=runner)
    assert cal.num_prompts == 100 and cal.sizing_reason == "cap"


def test_prefill_o1_skips_floor():
    # tiny t_req would put the floor at ceil(96 + 64*90/0.05) = 115296 -> capped; rate wins
    n, why = size_requests_floored(192, 12.0, 0.05, 96, 64, output_len=1)
    assert (n, why) == (1440, "rate")
    n, why = size_requests_floored(192, 12.0, 0.05, 96, 64, output_len=2)
    assert why == "cap"


def test_prefill_o1_uses_120s_target(tmp_path):
    PREFILL = Config(block="prefill", max_num_seqs=64, input_len=256, output_len=1,
                     dataset="random")

    def runner(cmd, **kw):
        p = dict(pairs(cmd))
        (Path(p["--result-dir"]) / p["--result-filename"]).write_text(
            (FIX / "bench_detailed.json").read_text())
        return subprocess.CompletedProcess(cmd, 0, "", "")

    cal = calibrate(PREFILL, "m", "http://x", tmp_path, runner=runner)
    assert cal.target_s == 120.0 and cal.sizing_reason == "rate"
    assert cal.num_prompts == 5760  # ceil(192 * 120 / 4.0)
    cal = calibrate(BATCH, "m", "http://x", tmp_path, runner=runner)
    assert cal.target_s == 90.0


def test_floored_cap_reason():
    assert size_requests_floored(10, 0.01, 1.0, 96, 64, cap=500) == (500, "cap")
    # cap above both rate and floor -> not "cap"
    assert size_requests_floored(192, 480.0, 160.0, 96, 64, cap=1000)[1] == "wave_floor"


def test_t_req_empty_itl_returns_ttft(tmp_path):
    p = tmp_path / "b.json"
    _write_bench(p, [0.4, 0.6], [[], []], ["", ""], [1, 1])
    assert compute_t_req(p, 192, 480.0, 96) == (0.5, "per_request")
