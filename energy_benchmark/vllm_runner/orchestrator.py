"""Sweep orchestrator: one server per max_num_seqs group, per-config isolation, resume."""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping

from .config import Config, Sweep, expand_grid
from .load import calibrate as default_calibrate
from .energy import EnergySampler, GpuReader
from .location import assert_gpu, load_facility, probe
from .record import (
    append_record, build_record, completed_keys, failed_record, skipped_record,
)
from .steady import MAX_GAP_SAMPLES, find_steady_window


@dataclass
class Timings:
    warmup_s: float = 120
    idle_s: float = 180
    cooldown_s: float = 20
    end_idle_s: float = 60
    group_warmup_s: float = 60


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


REPO_ROOT = Path(__file__).resolve().parents[2]  # /root inside the Modal container


def resolve_prompts(sweep: Sweep, cfg: Config, repo_root: Path) -> str | None:
    """Prompts file for `cfg`: None for synthetic configs; a checked path for realistic ones."""
    if cfg.dataset != "lm-arena-chat":
        return None
    if not sweep.realistic_prompts:
        raise ValueError("realistic config requires sweep.realistic_prompts in the YAML")
    path = Path(sweep.realistic_prompts)
    if not path.is_absolute():
        path = Path(repo_root) / path
    if not path.is_file():
        raise FileNotFoundError(
            f"realistic prompts file not found: {path} "
            f"(sweep.realistic_prompts={sweep.realistic_prompts!r})")
    return str(path)


def _warm_cfg(cfg: Config, group: list[Config]) -> Config:
    """Warm up with a synthetic config when possible, so a missing prompts file only
    fails the realistic config and not the whole group."""
    if cfg.dataset != "lm-arena-chat":
        return cfg
    return next((c for c in group if c.dataset != "lm-arena-chat"), cfg)


def _warm_up(cfg, model_id, server, raw_dir, calibrate_fn, load_fn, clock, minimum_s,
             prompts_path=None) -> None:
    """Discarded load against a freshly started server until `minimum_s` has elapsed.

    Results are written under raw/warmup/ and never recorded. Padding repeats
    the load (real work), not sleep, so caches and clocks reach steady state.
    """
    t0 = clock()
    wdir = raw_dir / "warmup"
    n = calibrate_fn(cfg, model_id, server.base_url, wdir, prompts_path).num_prompts
    load_fn(cfg, model_id, server.base_url, wdir, n, prompts_path)
    while clock() - t0 < minimum_s:
        load_fn(cfg, model_id, server.base_url, wdir, n, prompts_path)


def reset_prefix_cache(base_url: str, post=None, sleep=time.sleep, attempts: int = 5) -> None:
    """POST /reset_prefix_cache (needs VLLM_SERVER_DEV_MODE=1; vllm/entrypoints/serve/dev/cache).

    Requires HTTP 200 and {"success": true}. vLLM answers success=false while blocks are
    still held, so that case is retried; anything else raises RuntimeError.
    """
    if post is None:
        import requests

        post = requests.post
    detail = ""
    for i in range(attempts):
        try:
            resp = post(f"{base_url}/reset_prefix_cache", timeout=30)
        except Exception as exc:
            raise RuntimeError(f"reset_prefix_cache request failed: {exc}") from exc
        if resp.status_code != 200:
            raise RuntimeError(
                f"reset_prefix_cache returned HTTP {resp.status_code} "
                "(is VLLM_SERVER_DEV_MODE=1 set on the server?)")
        try:
            ok = bool(resp.json().get("success"))
        except Exception:
            ok = False
        if ok:
            return
        detail = "success=false"
        if i < attempts - 1:
            sleep(1.0)
    raise RuntimeError(f"reset_prefix_cache did not succeed after {attempts} attempts ({detail})")


def _group(pairs: list[tuple[Config, str | None]]) -> dict[int, list[Config]]:
    groups: dict[int, list[Config]] = {}
    for cfg, _ in pairs:
        groups.setdefault(cfg.max_num_seqs, []).append(cfg)
    return groups


def run_sweep(
    sweep: Sweep,
    out_dir: Path,
    *,
    reader: GpuReader,
    server_factory: Callable,
    load_fn: Callable,
    poller_factory: Callable,
    cc_factory: Callable,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.time,
    timings: Timings = Timings(),
    facility_path: Path | None = None,
    env: Mapping[str, str] = os.environ,
    sampler_factory: Callable | None = None,
    calibrate_fn: Callable | None = None,
    repo_root: Path | None = None,
    reset_cache_fn: Callable[[str], None] | None = None,
    redo: set[str] | None = None,
) -> Path:
    out_dir = Path(out_dir)
    sweep_dir = out_dir / sweep.name
    raw_dir = sweep_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    records_path = sweep_dir / "records.jsonl"

    # Abort before any server starts if this is not the GPU we promised.
    assert_gpu(reader, sweep.expected_gpu)

    run_id = f"{sweep.name}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run_ctx = {
        "run_id": run_id,
        "vllm_version": None,
        "image_digest": env.get("VLLM_IMAGE_DIGEST"),
        "location": probe(),
        "facility": load_facility(facility_path) if facility_path else None,
        "codecarbon": None,
        "t_start": None,
        "t_end": None,
    }

    pairs = expand_grid(sweep)
    redo = set(redo or ())
    unknown = redo - {c.key for c, _ in pairs}
    if unknown:
        raise ValueError(f"unknown --redo config keys: {sorted(unknown)}")
    # Redo keys re-run even with an ok record; the new record is appended (latest wins).
    done = completed_keys(records_path) - redo
    for cfg, reason in pairs:
        if reason is not None and cfg.key not in done:
            append_record(records_path, skipped_record(sweep, cfg, reason, run_ctx))
            done.add(cfg.key)

    runnable = [(c, r) for c, r in pairs if r is None]
    groups = _group(runnable)

    factory = sampler_factory or (lambda r: EnergySampler(r, clock=clock))
    sampler = factory(reader)
    sampler.start()
    sref = {"s": sampler, "factory": factory, "reader": reader, "restarted": False}
    try:
        _run_groups(
            sweep, groups, done, records_path, raw_dir, run_ctx, sref,
            server_factory, calibrate_fn or default_calibrate, load_fn,
            poller_factory, cc_factory, sleep, clock, timings,
            Path(repo_root) if repo_root is not None else REPO_ROOT,
            reset_cache_fn or reset_prefix_cache,
        )
    finally:
        # Never let a sampler error replace the exception already propagating
        # (including KeyboardInterrupt); the failure is already in the records.
        try:
            sref["s"].stop()
        except Exception:
            pass
    return records_path


def _ensure_sampler(sref) -> None:
    """Replace a failed sampler with a fresh one; abort the sweep if that fails."""
    if not sref["s"].failed():
        return
    try:
        sref["s"].stop()
    except Exception:
        pass
    try:
        new = sref["factory"](sref["reader"])
        new.start()
    except Exception as exc:
        raise RuntimeError(f"energy sampler failed and could not be restarted: {exc}") from exc
    sref["s"] = new
    sref["restarted"] = True


def _flag_restart(rec: dict, sref) -> dict:
    if sref["restarted"]:
        rec["sampler_restarted"] = True
        sref["restarted"] = False
    return rec


def _run_groups(
    sweep, groups, done, records_path, raw_dir, run_ctx, sref,
    server_factory, calibrate_fn, load_fn, poller_factory, cc_factory, sleep, clock, timings,
    repo_root, reset_cache_fn,
) -> None:
    model = sweep.model
    idle_per_gpu: float | None = None
    warmed = False
    server_up = False
    pending_groups = [
        (b, [c for c in cfgs if c.key not in done]) for b, cfgs in groups.items()
    ]
    pending_groups = [(b, cs) for b, cs in pending_groups if cs]
    last_server = None

    def new_server(b):
        s = server_factory(model.model_id, model.revision, sweep.vllm_args, b)
        s.__enter__()
        return s

    def close(s):
        try:
            s.__exit__(None, None, None)
        except Exception:
            pass

    for gi, (b, cfgs) in enumerate(pending_groups):
        server = None
        try:
            try:
                server = new_server(b)
                run_ctx["vllm_version"] = server.version()
                wc = _warm_cfg(cfgs[0], cfgs)
                _warm_up(wc, model.model_id, server, raw_dir, calibrate_fn, load_fn,
                         clock, timings.group_warmup_s if warmed else timings.warmup_s,
                         resolve_prompts(sweep, wc, repo_root))
                warmed = True
                if idle_per_gpu is None:
                    t0 = clock()
                    sleep(timings.idle_s)
                    sref["s"].sample_once()
                    t1 = clock()
                    idle_per_gpu = sref["s"].avg_power_w(t0, t1) / sweep.gpu_count
            except Exception as exc:
                for cfg in cfgs:
                    append_record(records_path, failed_record(
                        sweep, cfg, f"group setup failed: {exc}", dict(run_ctx)))
                continue

            for cfg in cfgs:
                if server is None or not server.alive():
                    if server is not None:
                        close(server)
                    server = None
                    try:
                        server = new_server(b)
                        run_ctx["vllm_version"] = server.version()
                        wc = _warm_cfg(cfg, cfgs)
                        _warm_up(wc, model.model_id, server, raw_dir, calibrate_fn, load_fn,
                                 clock, timings.group_warmup_s,
                                 resolve_prompts(sweep, wc, repo_root))
                    except Exception as exc:
                        if server is not None:
                            close(server)
                        server = None
                        append_record(records_path, failed_record(
                            sweep, cfg, f"server restart failed: {exc}", dict(run_ctx)))
                        continue
                _ensure_sampler(sref)  # aborts the sweep if it cannot be restarted
                try:
                    rec = _measure(sweep, cfg, server, idle_per_gpu, raw_dir, run_ctx,
                                   sref["s"], calibrate_fn, load_fn, poller_factory,
                                   cc_factory, clock, repo_root, reset_cache_fn)
                except Exception as exc:
                    rec = failed_record(sweep, cfg, str(exc), dict(run_ctx))
                append_record(records_path, _flag_restart(rec, sref))
                sleep(timings.cooldown_s)

            if server is not None and server.alive() and gi == len(pending_groups) - 1 and idle_per_gpu is not None:
                try:
                    t0 = clock()
                    sleep(timings.end_idle_s)
                    sref["s"].sample_once()
                    t1 = clock()
                    end = sref["s"].avg_power_w(t0, t1) / sweep.gpu_count
                    append_record(records_path, {
                        "status": "end_idle",
                        "run_id": run_ctx["run_id"],
                        "idle_power_watts_end": end,
                    })
                except Exception:
                    pass  # end idle is a drift check; never fail the sweep over it
        finally:
            if server is not None:
                close(server)


def _measure(sweep, cfg, server, idle_per_gpu, raw_dir, run_ctx, sampler,
             calibrate_fn, load_fn, poller_factory, cc_factory, clock, repo_root, reset_cache_fn) -> dict:
    model_id = sweep.model.model_id
    prompts_path = resolve_prompts(sweep, cfg, repo_root)  # raises -> this config fails only
    # Calibration (and its server warm-up) runs outside the measured window.
    calibration = calibrate_fn(cfg, model_id, server.base_url, raw_dir, prompts_path)
    n = calibration.num_prompts

    # Calibration (and warm-up) sent the same seeded prompts: drop their cached prefixes so the
    # measured window pays full prefill. A failed reset fails this config only.
    reset_cache_fn(server.base_url)

    poller = poller_factory(server.base_url + "/metrics")
    cc = None
    cc_started = False
    ctx = dict(run_ctx)
    ctx["sizing"] = asdict(calibration)
    cc_result = None
    try:
        try:
            cc = cc_factory()
            cc.start(cfg.key)
            cc_started = True
        except Exception:
            cc = None
        sampler.sample_once()
        poller.start()
        ctx["t_start"] = clock()
        requests = load_fn(cfg, model_id, server.base_url, raw_dir, n, prompts_path)
        ctx["t_end"] = clock()
        sampler.sample_once()
    finally:
        try:
            poller.stop()
        except Exception:
            pass
        if cc is not None and cc_started:
            try:
                cc_result = cc.stop()
            except Exception:
                cc_result = None
    ctx["codecarbon"] = cc_result

    if not server.alive():
        raise RuntimeError(
            f"vllm server died during run, exit code {getattr(server, 'returncode', None)}"
        )
    if not any(r.success for r in requests):
        raise RuntimeError("no requests succeeded")

    samples = poller.samples()
    t_start, t_end = ctx["t_start"], ctx["t_end"]
    _write_jsonl(raw_dir / f"{cfg.key}-metrics.jsonl", [asdict(s) for s in samples])
    _write_jsonl(raw_dir / f"{cfg.key}-energy.jsonl",
                 [r for r in sampler.rows() if t_start - 1 <= r["t"] <= t_end + 1])

    window = find_steady_window(
        samples, cfg.max_num_seqs, max_gap_samples=MAX_GAP_SAMPLES,
        prefill_only=cfg.output_len == 1,
    )
    energy_j, source = sampler.energy_j(window.t0, window.t1)
    whole_j, _ = sampler.energy_j(t_start, t_end)
    avg_w = sampler.avg_power_w(t_start, t_end)
    return build_record(
        sweep=sweep, cfg=cfg, window=window, energy_j=energy_j, energy_source=source,
        whole_run_energy_j=whole_j, avg_power_w=avg_w, idle_power_w_per_gpu=idle_per_gpu,
        samples=samples, requests=requests, run_ctx=ctx,
    )
