from energy_benchmark.vllm_runner.gates import check_gates


def rec(key="batch-b8-i1024-o512-r0", cc=100.0, nvml=100.0, ept=1.0, stable=True, dur=90.0):
    return {
        "status": "ok", "config_key": key, "energy_per_token_joules": ept,
        "is_stable": stable, "steady_state_duration_seconds": dur,
        "whole_run_energy_joules": nvml,
        "codecarbon": None if cc is None else {"gpu_energy_J": cc},
    }


def res(records):
    return {n: (ok, d) for n, ok, d in check_gates(records)}


def repeats(vals):
    return [rec(f"batch-b64-i1024-o512-r{i}", ept=v) for i, v in enumerate(vals)]


def test_latest_record_wins_in_gates():
    recs = repeats([1.0, 1.0, 1.0])
    recs.append({"status": "end_idle"})
    recs.append(rec("batch-b64-i1024-o512-r2", ept=2.0))  # redo of r2: spread now fails
    assert not res(recs)["repeat_spread"][0]
    recs.append(rec("batch-b64-i1024-o512-r2", ept=1.0))  # redo again: passes
    assert res(recs)["repeat_spread"][0]


def test_no_ok_records_fails_all():
    out = check_gates([{"status": "failed", "config_key": "x"}, {"status": "end_idle"}])
    assert len(out) == 3
    assert all(not ok and d == "no ok records" for _, ok, d in out)


def test_cc_pass_at_threshold():
    assert res([rec(cc=102.0)])["codecarbon_vs_nvml"][0]


def test_cc_fail_over_threshold():
    ok, d = res([rec(key="kk", cc=102.1)])["codecarbon_vs_nvml"]
    assert not ok and "kk" in d


def test_cc_missing_fails_and_names_config():
    ok, d = res([rec(key="kk", cc=None)])["codecarbon_vs_nvml"]
    assert not ok and "kk" in d
    r = rec(key="gg")
    r["codecarbon"] = {"modeled": True}
    ok, d = res([r])["codecarbon_vs_nvml"]
    assert not ok and "gg" in d


def test_spread_pass():
    assert res(repeats([0.96, 1.04, 1.0]))["repeat_spread"][0]
    assert res(repeats([1.0, 1.1]))["repeat_spread"][0]  # 4.76%


def test_spread_fail():
    assert not res(repeats([1.0, 1.0, 1.2]))["repeat_spread"][0]


def test_spread_insufficient():
    ok, d = res(repeats([1.0]) + [rec()])["repeat_spread"]
    assert not ok and d == "insufficient repeats"


def test_steady_pass_at_60():
    assert res([rec(dur=60.0)])["steady_window"][0]


def test_steady_fail_short_or_unstable():
    assert not res([rec(dur=59.9)])["steady_window"][0]
    assert not res([rec(stable=False)])["steady_window"][0]
