"""Scrape vLLM's Prometheus /metrics endpoint into MetricsSample objects.

Metric names verified against vLLM v0.33.0 (vllm/v1/metrics/loggers.py).
Counters are exposed by prometheus_client with a ``_total`` suffix.
"""
from __future__ import annotations

import re
import threading
import time

import requests

from energy_benchmark.vllm_runner.steady import MetricsSample

RUNNING = "vllm:num_requests_running"
WAITING = "vllm:num_requests_waiting"
KV_NEW = "vllm:kv_cache_usage_perc"
KV_OLD = "vllm:gpu_cache_usage_perc"
PROMPT = "vllm:prompt_tokens_total"
GENERATION = "vllm:generation_tokens_total"
PREFIX_QUERIES = "vllm:prefix_cache_queries_total"
PREFIX_HITS = "vllm:prefix_cache_hits_total"

_LINE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{.*\})?\s+(\S+)")


def parse_metrics(text: str, t: float) -> MetricsSample:
    """Parse Prometheus text; values are summed across label sets.

    Missing counters/gauges are 0; missing KV usage is None. KV usage is a
    fraction in 0..1 in vLLM (1 means 100 percent), so no rescaling is done.
    """
    sums: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m:
            continue
        try:
            v = float(m.group(2))
        except ValueError:
            continue
        sums[m.group(1)] = sums.get(m.group(1), 0.0) + v
    kv = sums.get(KV_NEW, sums.get(KV_OLD))
    return MetricsSample(
        t=t,
        running=sums.get(RUNNING, 0.0),
        waiting=sums.get(WAITING, 0.0),
        kv_usage=kv,
        prompt_tokens_total=sums.get(PROMPT, 0.0),
        generation_tokens_total=sums.get(GENERATION, 0.0),
        prefix_cache_queries=sums.get(PREFIX_QUERIES),
        prefix_cache_hits=sums.get(PREFIX_HITS),
    )


class MetricsPoller:
    def __init__(self, url: str, hz: float = 1.0, get=requests.get, clock=time.time):
        self._url = url
        self._period = 1.0 / hz
        self._get = get
        self._clock = clock
        self._samples: list[MetricsSample] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _tick(self) -> None:
        try:
            resp = self._get(self._url, timeout=2)
            resp.raise_for_status()
            sample = parse_metrics(resp.text, self._clock())
        except Exception:
            return  # skip this tick
        with self._lock:
            self._samples.append(sample)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._tick()
            self._stop.wait(self._period)

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def samples(self) -> list[MetricsSample]:
        with self._lock:
            return sorted(self._samples, key=lambda s: s.t)
