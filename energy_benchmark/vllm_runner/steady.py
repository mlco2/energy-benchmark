"""Steady-state window detection over scraped vLLM metrics samples."""
from __future__ import annotations

from dataclasses import dataclass

RUNNING_FRACTION = 0.85
KV_USAGE_THRESHOLD = 0.90
MAX_GAP_SAMPLES = 2  # R11: dips bridged inside a saturated run


@dataclass
class MetricsSample:
    t: float
    running: float
    waiting: float
    kv_usage: float | None  # fraction in 0..1; None when the metric is unavailable
    prompt_tokens_total: float
    generation_tokens_total: float
    # vLLM prefix-cache counters (tokens); None when /metrics does not expose them
    prefix_cache_queries: float | None = None
    prefix_cache_hits: float | None = None


@dataclass
class Window:
    t0: float
    t1: float
    stable: bool


def _saturated(s: MetricsSample, max_num_seqs: int, prefill_only: bool = False) -> bool:
    if s.waiting <= 0:
        return False
    if prefill_only:
        # R21: prefill steps are bound by the per-step token budget, not max_num_seqs
        return True
    if s.running >= RUNNING_FRACTION * max_num_seqs:
        return True
    return s.kv_usage is not None and s.kv_usage >= KV_USAGE_THRESHOLD


def find_steady_window(
    samples: list[MetricsSample],
    max_num_seqs: int,
    min_s: float = 20.0,
    max_gap_samples: int = MAX_GAP_SAMPLES,
    prefill_only: bool = False,
) -> Window:
    """Longest saturated run (earliest on ties) if >= min_s long; otherwise the
    whole active run with stable=False.

    A run may contain gaps of at most `max_gap_samples` consecutive unsaturated
    samples (synchronized completion waves under fixed output lengths cause
    brief dips), provided saturated samples follow. The run spans its first to
    its last saturated sample, so trailing dips are excluded.

    With `prefill_only` (output_len == 1) a sample is saturated iff waiting > 0.

    Samples must be sorted by t. Run duration is t_last - t_first.
    """
    if not samples:
        raise ValueError("no samples")

    best: tuple[float, float] | None = None
    start = last = None
    gap = 0

    def close() -> None:
        nonlocal best
        if start is not None and (best is None or last - start > best[1] - best[0]):
            best = (start, last)

    for s in samples:
        if _saturated(s, max_num_seqs, prefill_only):
            if start is None:
                start = s.t
            last = s.t
            gap = 0
            continue
        if start is not None:
            gap += 1
            if gap > max_gap_samples:
                close()
                start = last = None
                gap = 0
    close()

    if best is not None and best[1] - best[0] >= min_s:
        return Window(best[0], best[1], True)

    active = [s.t for s in samples if s.running > 0]
    if not active:
        raise ValueError("no sample with running > 0")
    return Window(active[0], active[-1], False)
