"""Offline recompute of window-dependent record fields from raw sample files (R11)."""
from __future__ import annotations

import json
from pathlib import Path

from .energy import EnergySampler
from .record import window_fields
from .steady import MAX_GAP_SAMPLES, MetricsSample, find_steady_window

RULE = f"R11 max_gap_samples={MAX_GAP_SAMPLES}"


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def recompute_record(rec: dict, raw_dir: Path) -> dict:
    key = rec["config_key"]
    samples = [MetricsSample(**r) for r in _read_jsonl(raw_dir / f"{key}-metrics.jsonl")]
    sampler = EnergySampler.from_rows(_read_jsonl(raw_dir / f"{key}-energy.jsonl"))
    seqs = rec["max_num_seqs"]

    window = find_steady_window(
        samples, seqs, max_gap_samples=MAX_GAP_SAMPLES, prefill_only=rec.get("output_len") == 1
    )
    energy_j, source = sampler.energy_j(window.t0, window.t1)

    new = dict(rec)
    new["energy_source"] = source
    new.update(window_fields(
        window, energy_j, samples, block=rec.get("config_block"), max_num_seqs=seqs,
        idle_power_w_per_gpu=rec["idle_power_watts_loaded"], num_gpus=rec["num_gpus"],
        avg_out=rec.get("avg_output_len"),
    ))
    new.update({
        "recomputed": {"rule": RULE, "from": rec.get("run_id")},
    })
    return new


def recompute_records(records_path: Path, raw_dir: Path, out_path: Path) -> Path:
    raw_dir = Path(raw_dir)
    out = []
    for line in Path(records_path).read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("status") == "ok":
            rec = recompute_record(rec, raw_dir)
        out.append(rec)
    out_path = Path(out_path)
    out_path.write_text("".join(json.dumps(r) + "\n" for r in out))
    return out_path
