"""ML.ENERGY-compatible per-configuration records (JSONL).

SCHEMA_REF pins ml-energy/data `mlenergy/data/records/runs.py` (class LLMRun).
Field semantics were compared against it; where ours differ, OUR field carries
a distinct name (suffix `_ours`) and the compatible name keeps their meaning:

- `energy_per_request_joules`: theirs = energy_per_token * avg_output_len
  (steady state). Same here. Whole-run energy / completed requests is
  `energy_per_request_joules_whole_run_ours`.
- `request_throughput_req_per_sec`: theirs = steady-state output throughput /
  avg_output_len. Same here. Successful requests / whole-run duration is
  `request_throughput_whole_run_req_per_sec_ours`.
- `prompt_tokens`: theirs = server `vllm:prompt_tokens_total` at the last
  snapshot (whole run). Same here (last sample). The client-side sum over
  successful requests is `prompt_tokens_client_ours`.
- `avg_power_watts`: theirs = steady_state_energy / duration. Same here; the
  caller-supplied `avg_power_w` is kept as `avg_power_watts_run_ours`.
- `mean/median/p50/p90/p95/p99_itl_ms`: same names; ours use the raw
  per-token ITLs of successful requests, without their chunked-ITL smoothing.
- `prefix_cache_hits`: theirs is a token count; the samples carry no such
  counter, so it is None.
Other fields (steady_state_*, output_throughput, totals, avg_batch_size,
is_stable) match their meaning.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .config import Config, Sweep
from .load import RequestResult
from .steady import MetricsSample, Window

SCHEMA_REF = "67036c38d0dc7c8f433ab5b5b71fe3796e7e4a54"
KV_LIMITED_FRACTION = 0.85


def _interp(samples: list[MetricsSample], t: float, attr: str) -> float:
    if not samples:
        raise ValueError("no metrics samples")
    s = sorted(samples, key=lambda x: x.t)
    if t <= s[0].t:
        return getattr(s[0], attr)
    if t >= s[-1].t:
        return getattr(s[-1], attr)
    for a, b in zip(s, s[1:]):
        if a.t <= t <= b.t:
            if b.t == a.t:
                return getattr(b, attr)
            f = (t - a.t) / (b.t - a.t)
            return getattr(a, attr) + f * (getattr(b, attr) - getattr(a, attr))
    return getattr(s[-1], attr)


def _delta(samples: list[MetricsSample], w: Window, attr: str) -> float:
    return _interp(samples, w.t1, attr) - _interp(samples, w.t0, attr)


def _prefix_hit_rate(samples: list[MetricsSample], w: Window) -> float | None:
    """Prefix-cache hits / queries (tokens) over the window; None if unavailable."""
    pts = [s for s in samples if s.prefix_cache_queries is not None and s.prefix_cache_hits is not None]
    if len(pts) < 2:
        return None
    q = _delta(pts, w, "prefix_cache_queries")
    return _delta(pts, w, "prefix_cache_hits") / q if q > 0 else None


def _pcts(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "median": None, "p90": None, "p95": None, "p99": None}
    a = np.asarray(values, dtype=float) * 1000.0
    return {
        "mean": float(a.mean()),
        "median": float(np.percentile(a, 50)),
        "p90": float(np.percentile(a, 90)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
    }


def _arg(args: list[str], flag: str, default):
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args):
            return args[i + 1]
        if a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return default


def _identity(sweep: Sweep, cfg: Config, run_ctx: dict) -> dict:
    return {
        "model_id": sweep.model.model_id,
        "model_revision": sweep.model.revision,
        "config_key": cfg.key,
        "config_block": cfg.block,
        "max_num_seqs": cfg.max_num_seqs,
        "input_len": cfg.input_len,
        "output_len": cfg.output_len,
        "repeat_idx": cfg.repeat_idx,
        "run_id": run_ctx.get("run_id"),
        "schema_ref": SCHEMA_REF,
        "location": run_ctx.get("location"),
        "facility": run_ctx.get("facility"),
    }


def failed_record(sweep: Sweep, cfg: Config, error: str, run_ctx: dict) -> dict:
    return {**_identity(sweep, cfg, run_ctx), "status": "failed", "error": error}


def skipped_record(sweep: Sweep, cfg: Config, reason: str, run_ctx: dict) -> dict:
    return {**_identity(sweep, cfg, run_ctx), "status": "skipped", "skip_reason": reason}


def window_fields(
    window: Window,
    energy_j: float,
    samples: list[MetricsSample],
    *,
    block: str,
    max_num_seqs: int,
    idle_power_w_per_gpu: float,
    num_gpus: int,
    avg_out: float | None,
) -> dict:
    """All window-dependent record fields. Shared by build_record and the offline
    recompute so a recomputed record equals what a live run would write."""
    duration = window.t1 - window.t0
    gen_delta = _delta(samples, window, "generation_tokens_total")
    prompt_delta = _delta(samples, window, "prompt_tokens_total")
    idle_j = idle_power_w_per_gpu * num_gpus * duration
    in_win = [s.running for s in samples if window.t0 <= s.t <= window.t1]
    avg_batch = float(np.mean(in_win)) if in_win else None
    kv_limited = bool(
        window.stable
        and avg_batch is not None
        and avg_batch < KV_LIMITED_FRACTION * max_num_seqs
    )
    ept = energy_j / gen_delta if gen_delta > 0 else None
    out_tp = gen_delta / duration if duration > 0 else None
    return {
        "steady_state_energy_joules": energy_j,
        "steady_state_duration_seconds": duration,
        "is_stable": window.stable,
        "kv_limited": kv_limited,
        "energy_per_token_joules": ept,
        "energy_per_token_joules_idle_subtracted": (
            (energy_j - idle_j) / gen_delta if gen_delta > 0 else None
        ),
        "energy_per_input_token_joules": (
            energy_j / prompt_delta if block == "prefill" and prompt_delta > 0 else None
        ),
        "energy_per_request_joules": ept * avg_out if ept is not None and avg_out else None,
        "avg_power_watts": energy_j / duration if duration > 0 else None,
        "output_throughput_tokens_per_sec": out_tp,
        "request_throughput_req_per_sec": (
            out_tp / avg_out if out_tp is not None and avg_out else None
        ),
        "avg_batch_size": avg_batch,
        "window_prompt_tokens": prompt_delta,
        "window_output_tokens": gen_delta,
        "window_prefix_cache_hit_rate": _prefix_hit_rate(samples, window),
    }


def build_record(
    *,
    sweep: Sweep,
    cfg: Config,
    window: Window,
    energy_j: float,
    energy_source: str,
    whole_run_energy_j: float,
    avg_power_w: float,
    idle_power_w_per_gpu: float,
    samples: list[MetricsSample],
    requests: list[RequestResult],
    run_ctx: dict,
) -> dict:
    """Build an ok record.

    `energy_per_request_joules` follows runs.py (energy_per_token * avg_output_len);
    whole_run_energy_j / completed_requests is the `_whole_run_ours` variant.
    """
    ok = [r for r in requests if r.success]
    completed = len(ok)
    total_out = sum(r.output_len for r in ok)
    avg_out = total_out / completed if completed else None
    itl = _pcts([x for r in ok for x in r.itl_s])
    ttft = _pcts([r.ttft_s for r in ok])
    run_dur = run_ctx["t_end"] - run_ctx["t_start"]

    wf = window_fields(
        window, energy_j, samples, block=cfg.block, max_num_seqs=cfg.max_num_seqs,
        idle_power_w_per_gpu=idle_power_w_per_gpu, num_gpus=sweep.gpu_count, avg_out=avg_out,
    )
    sorted_s = sorted(samples, key=lambda x: x.t)
    va = sweep.vllm_args

    return {
        **_identity(sweep, cfg, run_ctx),
        "status": "ok",
        "architecture": sweep.model.architecture,
        "total_params_billions": sweep.model.total_params_b,
        "activated_params_billions": sweep.model.active_params_b,
        "weight_precision": sweep.model.weight_precision,
        "gpu_model": sweep.gpu,
        "num_gpus": sweep.gpu_count,
        "tensor_parallel": int(_arg(va, "--tensor-parallel-size", 1)),
        "expert_parallel": "--enable-expert-parallel" in va,
        "data_parallel": int(_arg(va, "--data-parallel-size", 1)),
        "vllm_args": list(va),
        "vllm_env": dict(sweep.vllm_env),
        "vllm_version": run_ctx.get("vllm_version"),
        "image_digest": run_ctx.get("image_digest"),
        "codecarbon": run_ctx.get("codecarbon"),
        "sizing": run_ctx.get("sizing"),
        "energy_source": energy_source,
        **wf,
        "energy_per_request_joules_whole_run_ours": (
            whole_run_energy_j / completed if completed else None
        ),
        "avg_power_watts_run_ours": avg_power_w,
        "idle_power_watts_loaded": idle_power_w_per_gpu,
        "whole_run_energy_joules": whole_run_energy_j,
        "request_throughput_whole_run_req_per_sec_ours": (
            completed / run_dur if run_dur > 0 else None
        ),
        "total_output_tokens": total_out,
        "completed_requests": completed,
        "avg_output_len": avg_out,
        "prompt_tokens": sorted_s[-1].prompt_tokens_total if sorted_s else None,
        "prompt_tokens_client_ours": sum(r.input_len for r in ok),
        "mean_itl_ms": itl["mean"],
        "median_itl_ms": itl["median"],
        "p50_itl_ms": itl["median"],
        "p90_itl_ms": itl["p90"],
        "p95_itl_ms": itl["p95"],
        "p99_itl_ms": itl["p99"],
        "ttft_ms": ttft,
        "prefix_cache_hits": None,
        "ecologits_estimate": None,
    }


def append_record(path: Path, record: dict) -> None:
    with open(Path(path), "a") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()
        os.fsync(f.fileno())


def latest_by_key(records: list[dict]) -> list[dict]:
    """Keep only the last record per (model_id, config_key), in order of last occurrence.

    A redo appends a new record for the same config; the latest wins. Repeats (r0/r1/..)
    are distinct keys. Config-less lines keep the latest of each non-ok status (e.g.
    end_idle); config-less ok lines are all kept.
    """
    kept: dict = {}
    n_anon = 0
    for r in records:
        if "config_key" in r:
            key = ("cfg", r.get("model_id"), r["config_key"])
        elif r.get("status") != "ok":
            key = ("kind", r.get("status"))
        else:
            key = ("anon", n_anon)
            n_anon += 1
        kept.pop(key, None)
        kept[key] = r
    return list(kept.values())


def completed_keys(path: Path) -> set[str]:
    path = Path(path)
    if not path.exists():
        return set()
    records: list[dict] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    # Latest record per config wins: a failed redo makes the key pending again.
    return {
        r["config_key"] for r in latest_by_key(records)
        if r.get("status") in {"ok", "skipped"} and "config_key" in r
    }
