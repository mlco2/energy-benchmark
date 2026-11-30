"""Pilot gates over per-config records (Task 10)."""
from __future__ import annotations

from .record import latest_by_key

CC_TOL = 0.02
SPREAD_TOL = 0.05
MIN_WINDOW_S = 60.0
# vLLM random dataset yields chance 16-token block collisions (1-3% at short inputs).
HIT_RATE_FAIL = 0.05
HIT_RATE_WARN = 0.01
REPEAT_PREFIX = "batch-b64-i1024-o512-r"
GATES = ("codecarbon_vs_nvml", "repeat_spread", "steady_window")


def _cc_gate(ok: list[dict]) -> tuple[bool, str]:
    bad = []
    worst = 0.0
    for r in ok:
        key = r.get("config_key")
        cc = (r.get("codecarbon") or {}).get("gpu_energy_J")
        nvml = r.get("whole_run_energy_joules")
        if cc is None or not nvml:
            bad.append(f"{key}: missing data")
            continue
        diff = abs(cc - nvml) / nvml
        worst = max(worst, diff)
        if diff > CC_TOL:
            bad.append(f"{key}: {diff:.2%}")
    if bad:
        return False, "; ".join(bad)
    return True, f"max diff {worst:.2%} (<= {CC_TOL:.0%})"


def _spread_gate(ok: list[dict]) -> tuple[bool, str]:
    vals = [
        r["energy_per_token_joules"]
        for r in ok
        if str(r.get("config_key", "")).startswith(REPEAT_PREFIX)
        and r.get("energy_per_token_joules") is not None
    ]
    if len(vals) < 2:
        return False, "insufficient repeats"
    mean = sum(vals) / len(vals)
    if mean == 0:
        return False, "zero mean J/token"
    spread = max(abs(v - mean) for v in vals) / mean
    return spread <= SPREAD_TOL, f"spread {spread:.2%} over {len(vals)} repeats (<= {SPREAD_TOL:.0%})"


def _steady_gate(ok: list[dict]) -> tuple[bool, str]:
    bad = []
    warns = []
    unknown = 0
    for r in ok:
        dur = r.get("steady_state_duration_seconds")
        if not r.get("is_stable") or dur is None or dur < MIN_WINDOW_S:
            bad.append(f"{r.get('config_key')}: stable={r.get('is_stable')} dur={dur}")
        hit = r.get("window_prefix_cache_hit_rate")
        if hit is None:
            unknown += 1
        elif hit > HIT_RATE_FAIL:
            bad.append(f"{r.get('config_key')}: prefix cache hit rate {hit:.2%} > {HIT_RATE_FAIL:.0%}")
        elif hit > HIT_RATE_WARN:
            warns.append(f"{r.get('config_key')}: {hit:.2%}")
    if bad:
        return False, "; ".join(bad)
    note = f"; prefix-cache hit rate unavailable for {unknown}" if unknown else ""
    if warns:
        note += f"; WARN prefix-cache hit rate > {HIT_RATE_WARN:.0%}: " + ", ".join(warns)
    return True, f"all {len(ok)} stable, >= {MIN_WINDOW_S:.0f}s{note}"


def check_gates(records: list[dict]) -> list[tuple[str, bool, str]]:
    ok = [r for r in latest_by_key(records) if r.get("status") == "ok"]
    if not ok:
        return [(g, False, "no ok records") for g in GATES]
    fns = (_cc_gate, _spread_gate, _steady_gate)
    return [(g, *fn(ok)) for g, fn in zip(GATES, fns)]
