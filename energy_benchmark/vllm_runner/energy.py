"""GPU energy sampling via NVML.

The NVML total-energy counter (``nvmlDeviceGetTotalEnergyConsumption``, mJ) is
the source of truth. If it is unsupported, or goes backwards inside the
requested interval, energy falls back to trapezoidal integration of power
samples and is reported as ``"power_integration"``.
"""

from __future__ import annotations

import bisect
import threading
import time
from typing import Callable, Protocol

NVML_COUNTER = "nvml_counter"
POWER_INTEGRATION = "power_integration"
MIN_COVERAGE = 0.95


class GpuReader(Protocol):
    def count(self) -> int: ...
    def name(self, i: int) -> str: ...
    def energy_mj(self, i: int) -> int | None: ...
    def power_w(self, i: int) -> float: ...
    def serial(self, i: int) -> str: ...
    def driver(self) -> str: ...


class NvmlReader:
    """pynvml-backed reader. pynvml is imported lazily so no GPU is needed to import this module."""

    def __init__(self) -> None:
        import pynvml

        self._nvml = pynvml
        pynvml.nvmlInit()
        self._handles = [
            pynvml.nvmlDeviceGetHandleByIndex(i)
            for i in range(pynvml.nvmlDeviceGetCount())
        ]

    def count(self) -> int:
        return len(self._handles)

    def name(self, i: int) -> str:
        return _text(self._nvml.nvmlDeviceGetName(self._handles[i]))

    def energy_mj(self, i: int) -> int | None:
        try:
            return int(
                self._nvml.nvmlDeviceGetTotalEnergyConsumption(self._handles[i])
            )
        except self._nvml.NVMLError:
            return None

    def power_w(self, i: int) -> float:
        return self._nvml.nvmlDeviceGetPowerUsage(self._handles[i]) / 1000.0

    def serial(self, i: int) -> str:
        return _text(self._nvml.nvmlDeviceGetSerial(self._handles[i]))

    def driver(self) -> str:
        return _text(self._nvml.nvmlSystemGetDriverVersion())


def _text(value: str | bytes) -> str:
    return value.decode() if isinstance(value, bytes) else value


def _interp(ts: list[float], vs: list[float], t: float) -> float:
    """Linear interpolation of (ts, vs) at t; t must lie within [ts[0], ts[-1]]."""
    k = bisect.bisect_right(ts, t)
    if k >= len(ts):
        return vs[-1]
    if k == 0 or ts[k - 1] == t:
        return vs[max(k - 1, 0)]
    t0, t1, v0, v1 = ts[k - 1], ts[k], vs[k - 1], vs[k]
    return v0 + (v1 - v0) * (t - t0) / (t1 - t0)


class EnergySampler:
    def __init__(
        self,
        reader: GpuReader,
        hz: float = 10.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._reader = reader
        self._period = 1.0 / hz
        self._clock = clock
        self._samples: list[tuple[float, list[int | None], list[float]]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: Exception | None = None

    @classmethod
    def from_rows(cls, rows: list[dict]) -> "EnergySampler":
        """Replay saved `rows()` output for offline energy integration."""
        sampler = cls(reader=None)  # type: ignore[arg-type]
        sampler._samples = [(r["t"], list(r["energy_mj"]), list(r["power_w"])) for r in rows]
        return sampler

    def sample_once(self) -> None:
        n = self._reader.count()
        t = self._clock()
        energy = [self._reader.energy_mj(i) for i in range(n)]
        power = [self._reader.power_w(i) for i in range(n)]
        with self._lock:
            self._samples.append((t, energy, power))

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        self._raise_if_failed()

    def failed(self) -> bool:
        return self._error is not None

    def _raise_if_failed(self) -> None:
        if self._error is not None:
            raise RuntimeError(f"energy sampling failed: {self._error!r}") from self._error

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.sample_once()
            except Exception as exc:  # recorded and re-raised by stop()/energy_j
                self._error = exc
                return
            self._stop.wait(self._period)

    def rows(self) -> list[dict]:
        with self._lock:
            return [
                {"t": t, "energy_mj": list(e), "power_w": list(p)}
                for t, e, p in self._samples
            ]

    def _window(self, t0: float, t1: float):
        """Return (samples, a, b) with [a, b] = [t0, t1] clamped to the sampled range.

        Raises if the sampler failed, or if samples cover less than MIN_COVERAGE
        of the interval (clamping only absorbs small edge gaps).
        """
        self._raise_if_failed()
        if t1 <= t0:
            raise ValueError(f"empty interval: t1 ({t1}) <= t0 ({t0})")
        with self._lock:
            samples = list(self._samples)
        if len(samples) < 2:
            raise ValueError("need at least 2 samples")
        a, b = max(t0, samples[0][0]), min(t1, samples[-1][0])
        if b <= a:
            raise ValueError("interval does not overlap the sampled range")
        coverage = (b - a) / (t1 - t0)
        if coverage < MIN_COVERAGE:
            raise ValueError(
                f"samples cover only {coverage:.1%} of [{t0}, {t1}] "
                f"(minimum {MIN_COVERAGE:.0%})"
            )
        return samples, a, b

    def _counter_energy_j(self, samples, a: float, b: float) -> float | None:
        ts = [s[0] for s in samples]
        i0 = bisect.bisect_right(ts, a) - 1
        i1 = bisect.bisect_left(ts, b)
        total_mj = 0.0
        for g in range(len(samples[0][1])):
            vs = [s[1][g] for s in samples[i0 : i1 + 1]]
            if any(v is None for v in vs):
                return None
            if any(later < earlier for earlier, later in zip(vs, vs[1:])):
                return None
            span_ts = ts[i0 : i1 + 1]
            total_mj += _interp(span_ts, vs, b) - _interp(span_ts, vs, a)
        return total_mj / 1000.0

    def _integrated_energy_j(self, samples, a: float, b: float) -> float:
        ts = [s[0] for s in samples]
        total = 0.0
        for g in range(len(samples[0][2])):
            ps = [s[2][g] for s in samples]
            pts = [(a, _interp(ts, ps, a))]
            pts += [(t, p) for t, p in zip(ts, ps) if a < t < b]
            pts.append((b, _interp(ts, ps, b)))
            total += sum(
                (t1 - t0) * (p0 + p1) / 2.0
                for (t0, p0), (t1, p1) in zip(pts, pts[1:])
            )
        return total

    def energy_j(self, t0: float, t1: float) -> tuple[float, str]:
        samples, a, b = self._window(t0, t1)
        counter = self._counter_energy_j(samples, a, b)
        if counter is not None:
            return counter, NVML_COUNTER
        return self._integrated_energy_j(samples, a, b), POWER_INTEGRATION

    def avg_power_w(self, t0: float, t1: float) -> float:
        samples, a, b = self._window(t0, t1)
        return self._integrated_energy_j(samples, a, b) / (b - a)
