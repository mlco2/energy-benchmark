import time

import pytest

from energy_benchmark.vllm_runner.energy import EnergySampler


class FakeReader:
    """GPUs with scripted per-sample counters (mJ) and power (W)."""

    def __init__(self, counters, powers):
        self.counters = counters  # per GPU: list per sample, or None
        self.powers = powers  # per GPU: list per sample
        self.i = 0

    def count(self):
        return len(self.powers)

    def name(self, i):
        return f"fake-{i}"

    def serial(self, i):
        return f"serial-{i}"

    def driver(self):
        return "0.0"

    def energy_mj(self, i):
        c = self.counters[i]
        return None if c is None else c[self.i]

    def power_w(self, i):
        return self.powers[i][self.i]


def sampler_with_samples(counters, powers):
    """Sample at t=0,1,2,... for as many points as `powers` has per GPU."""
    n = len(powers[0])
    reader = FakeReader(counters, powers)
    times = iter(range(n))
    s = EnergySampler(reader, clock=lambda: float(next(times)))
    for k in range(n):
        reader.i = k
        s.sample_once()
    return s


def test_counter_energy_summed_over_gpus_and_interpolated():
    s = sampler_with_samples(
        counters=[[0, 1000, 2000, 3000], [0, 2000, 4000, 6000]],
        powers=[[1.0] * 4, [1.0] * 4],
    )
    e, src = s.energy_j(0.5, 2.5)
    assert src == "nvml_counter"
    assert e == pytest.approx(2.0 * 1.0 + 2.0 * 2.0)


def test_falls_back_to_power_integration_when_counter_missing():
    s = sampler_with_samples(counters=[None, None], powers=[[100] * 3, [100] * 3])
    e, src = s.energy_j(0, 2)
    assert src == "power_integration"
    assert e == pytest.approx(2 * 100 * 2)


def test_falls_back_when_one_gpu_counter_missing():
    s = sampler_with_samples(
        counters=[[0, 1000, 2000], None], powers=[[10] * 3, [10] * 3]
    )
    e, src = s.energy_j(0, 2)
    assert src == "power_integration"
    assert e == pytest.approx(40.0)


def test_falls_back_when_counter_goes_backwards():
    s = sampler_with_samples(
        counters=[[5000, 6000, 10, 1010], [0, 1000, 2000, 3000]],
        powers=[[50] * 4, [50] * 4],
    )
    e, src = s.energy_j(0, 3)
    assert src == "power_integration"
    assert e == pytest.approx(2 * 50 * 3)


def test_backwards_counter_outside_interval_is_ignored():
    s = sampler_with_samples(
        counters=[[5000, 6000, 10, 1010], [0, 1000, 2000, 3000]],
        powers=[[50] * 4, [50] * 4],
    )
    e, src = s.energy_j(2, 3)
    assert src == "nvml_counter"
    assert e == pytest.approx(1.0 + 1.0)


def test_avg_power_summed():
    s = sampler_with_samples(counters=[None, None], powers=[[70, 70], [70, 70]])
    assert s.avg_power_w(0, 1) == pytest.approx(140)


def test_avg_power_integrates_varying_power():
    s = sampler_with_samples(counters=[None], powers=[[0, 100, 100]])
    # trapezoid over [0,2]: 50 + 100 = 150 J over 2 s
    assert s.avg_power_w(0, 2) == pytest.approx(75)


def test_interval_clamped_to_sampled_range():
    s = sampler_with_samples(counters=[[0, 1000, 2000]], powers=[[1.0] * 3])
    e, _ = s.energy_j(-0.05, 2.05)
    assert e == pytest.approx(2.0)


def test_small_edge_gaps_are_absorbed():
    s = sampler_with_samples(
        counters=[[0, 1000, 2000, 3000]], powers=[[1.0] * 4]
    )
    e, src = s.energy_j(0.05, 2.95)
    assert src == "nvml_counter"
    assert e == pytest.approx(2.9)


def test_insufficient_coverage_raises():
    s = sampler_with_samples(counters=[[0, 1000, 2000]], powers=[[1.0] * 3])
    with pytest.raises(ValueError, match="cover"):
        s.energy_j(0, 10)
    with pytest.raises(ValueError, match="cover"):
        s.avg_power_w(0, 10)


class FailingReader(FakeReader):
    def power_w(self, i):
        self.calls = getattr(self, "calls", 0) + 1
        if self.calls == 3:
            raise RuntimeError("nvml boom")
        return 1.0


def test_sampler_thread_error_is_not_silent():
    s = EnergySampler(FailingReader([[0] * 10], [[1.0] * 10]), hz=1000.0)
    s.start()
    deadline = time.time() + 2
    while s._thread.is_alive() and time.time() < deadline:
        time.sleep(0.005)
    with pytest.raises(RuntimeError, match="nvml boom"):
        s.stop()
    with pytest.raises(RuntimeError, match="nvml boom"):
        s.energy_j(0, 1)
    with pytest.raises(RuntimeError, match="nvml boom"):
        s.avg_power_w(0, 1)


def test_invalid_intervals_raise():
    s = sampler_with_samples(counters=[[0, 1000, 2000]], powers=[[1.0] * 3])
    with pytest.raises(ValueError):
        s.energy_j(1, 1)
    with pytest.raises(ValueError):
        s.energy_j(2, 1)
    with pytest.raises(ValueError):
        s.energy_j(10, 20)  # entirely outside the sampled range


def test_too_few_samples_raises():
    s = sampler_with_samples(counters=[[0]], powers=[[1.0]])
    with pytest.raises(ValueError):
        s.energy_j(0, 1)


def test_rows_shape():
    s = sampler_with_samples(
        counters=[[0, 1000], [None, None]], powers=[[5.0, 6.0], [7.0, 8.0]]
    )
    assert s.rows() == [
        {"t": 0.0, "energy_mj": [0, None], "power_w": [5.0, 7.0]},
        {"t": 1.0, "energy_mj": [1000, None], "power_w": [6.0, 8.0]},
    ]


def test_background_thread_collects_samples_until_stopped():
    reader = FakeReader(counters=[[0] * 100_000], powers=[[1.0] * 100_000])
    s = EnergySampler(reader, hz=1000.0)
    s.start()
    deadline = time.time() + 2
    while len(s.rows()) < 3 and time.time() < deadline:
        time.sleep(0.005)
    s.stop()
    n = len(s.rows())
    assert n >= 3
    time.sleep(0.05)
    assert len(s.rows()) == n
