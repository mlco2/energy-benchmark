import pytest

from energy_benchmark.vllm_runner.steady import MetricsSample, Window, find_steady_window


def S(t, running, waiting, kv=0.1):
    return MetricsSample(t=t, running=running, waiting=waiting, kv_usage=kv,
                         prompt_tokens_total=0.0, generation_tokens_total=0.0)


def trace(segments, kv=0.1, end=None):
    """segments: list of (t_start, t_end, running, waiting); 1 Hz samples."""
    out = []
    for a, b, r, w in segments:
        out += [S(float(t), r, w, kv) for t in range(a, b + 1)]
    return out


def test_prefill_only_saturation_is_nonempty_queue():
    samples = trace([(0, 90, 5, 87)])
    assert not find_steady_window(samples, 64).stable
    w = find_steady_window(samples, 64, prefill_only=True)
    assert w.stable and (w.t0, w.t1) == (0, 90)


def test_prefill_only_still_needs_queue_gap_bridging_and_min_s():
    assert not find_steady_window(trace([(0, 90, 5, 0)]), 64, prefill_only=True).stable
    assert not find_steady_window(trace([(0, 10, 5, 87)]), 64, prefill_only=True).stable
    s = trace([(0, 30, 5, 87), (31, 32, 5, 0), (33, 80, 5, 87)])
    w = find_steady_window(s, 64, prefill_only=True)
    assert w.stable and w.t1 - w.t0 == 80


def test_decode_unchanged_when_prefill_only_false():
    samples = trace([(0, 9, 10, 0), (10, 80, 64, 30), (81, 90, 5, 0)])
    assert find_steady_window(samples, 64, prefill_only=False) == find_steady_window(samples, 64)


def test_decode_saturated_window():
    samples = trace([(0, 9, 10, 0), (10, 80, 64, 30), (81, 90, 5, 0)])
    w = find_steady_window(samples, 64)
    assert (w.t0, w.t1, w.stable) == (10, 80, True)


def test_kv_limited_counts_as_saturated():
    samples = trace([(0, 60, 40, 5)], kv=0.95)
    assert find_steady_window(samples, 64).stable


def test_no_queue_is_not_saturated():
    samples = trace([(0, 60, 64, 0)])
    assert not find_steady_window(samples, 64).stable


def test_picks_longest_run():
    samples = trace([(0, 25, 64, 3), (26, 39, 5, 0), (40, 100, 64, 3)])
    w = find_steady_window(samples, 64)
    assert w.t0 == 40 and w.t1 == 100 and w.stable


def test_tie_picks_earliest():
    samples = trace([(0, 30, 64, 3), (31, 39, 5, 0), (40, 70, 64, 3)])
    assert find_steady_window(samples, 64).t0 == 0


def test_short_run_falls_back_to_whole_run():
    samples = trace([(0, 4, 0, 0), (5, 9, 3, 0), (10, 25, 64, 3), (26, 30, 2, 0), (31, 35, 0, 0)])
    w = find_steady_window(samples, 64)
    assert not w.stable and w.t0 == 5 and w.t1 == 30


def test_missing_kv_metric_uses_running_only():
    samples = [S(float(t), 60, 5, None) for t in range(0, 40)]
    assert find_steady_window(samples, 64).stable


def test_missing_kv_low_running_not_saturated():
    samples = [S(float(t), 10, 5, None) for t in range(0, 40)]
    assert not find_steady_window(samples, 64).stable


def test_threshold_boundaries():
    # exactly 0.85*64 = 54.4 -> 55 saturated, 54 not
    assert find_steady_window(trace([(0, 30, 55, 1)]), 64).stable
    assert not find_steady_window(trace([(0, 30, 54, 1)]), 64).stable
    # kv exactly 0.90 counts
    assert find_steady_window(trace([(0, 30, 1, 1)], kv=0.90), 64).stable


def test_exactly_min_s_is_valid():
    assert find_steady_window(trace([(0, 20, 64, 1)]), 64).stable
    assert not find_steady_window(trace([(0, 19, 64, 1)]), 64).stable


def test_empty_raises():
    with pytest.raises(ValueError):
        find_steady_window([], 64)


def test_never_active_raises():
    with pytest.raises(ValueError):
        find_steady_window(trace([(0, 30, 0, 0)]), 64)


def _gap_trace(gap, tail_dip=0):
    return (trace([(0, 29, 64, 3)]) + trace([(30, 29 + gap, 10, 3)])
            + trace([(30 + gap, 70 + gap, 64, 3)])
            + (trace([(71 + gap, 70 + gap + tail_dip, 10, 3)]) if tail_dip else []))


@pytest.mark.parametrize("gap", [1, 2])
def test_small_dips_are_bridged(gap):
    w = find_steady_window(_gap_trace(gap), 64)
    assert (w.t0, w.t1, w.stable) == (0, 70 + gap, True)


def test_dip_of_three_splits_run():
    w = find_steady_window(_gap_trace(3), 64)
    # two runs: [0,29] (29 s) and [33,73] (40 s); longest wins
    assert (w.t0, w.t1, w.stable) == (33, 73, True)


def test_trailing_dip_excluded():
    samples = trace([(0, 40, 64, 3)]) + trace([(41, 42, 10, 3)])
    w = find_steady_window(samples, 64)
    assert (w.t0, w.t1) == (0, 40)


def test_pilot_pattern_one_window():
    samples = []
    for t in range(0, 91):
        dip = t % 8 == 7
        samples.append(S(float(t), 32 if dip else 64, 19 if dip else 3))
    w = find_steady_window(samples, 64)
    assert w.stable and w.t0 == 0 and w.t1 == 90


def test_custom_max_gap_zero_is_strict():
    w = find_steady_window(_gap_trace(1), 64, max_gap_samples=0)
    assert (w.t0, w.t1) == (31, 71)
