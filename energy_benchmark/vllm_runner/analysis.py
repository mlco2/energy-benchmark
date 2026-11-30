"""Analysis of vLLM runner records: summary, EcoLogits comparison, refit, models.json."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

from ecologits.impacts import llm as _llm

from .record import latest_by_key

ECOLOGITS_BATCH = 64
DECODE_BLOCKS = {"batch", "output"}
PREFILL_BLOCKS = {"input", "output", "batch"}


def ecologits_gpu_energy_wh(active_params_b: float, output_tokens: float, gpu_count: int) -> float:
    """Stock EcoLogits GPU energy (Wh) for `output_tokens` at batch 64.

    Calls ecologits.impacts.llm.gpu_energy (single GPU, returns kWh) with the stock
    alpha/beta/gamma, converts to Wh and multiplies by gpu_count.
    """
    kwh = _llm.gpu_energy(
        active_params_b, output_tokens, ECOLOGITS_BATCH,
        _llm.GPU_ENERGY_ALPHA, _llm.GPU_ENERGY_BETA, _llm.GPU_ENERGY_GAMMA,
    )
    return float(kwh) * 1000.0 * gpu_count


def _out_tokens(r: dict) -> float | None:
    v = r.get("window_output_tokens")
    if v is not None:
        return v
    e, ept = r.get("steady_state_energy_joules"), r.get("energy_per_token_joules")
    if e is not None and ept:
        return e / ept
    return None


def summarize(records: list[dict]) -> list[dict]:
    rows = []
    for r in latest_by_key(records):
        if r.get("status") != "ok" or not r.get("is_stable"):
            continue
        tokens = _out_tokens(r)
        gpus = r["num_gpus"]
        eco = (
            ecologits_gpu_energy_wh(r["activated_params_billions"], tokens, gpus)
            if tokens is not None else None
        )
        wh = r["steady_state_energy_joules"] / 3600.0
        rows.append({
            "model_id": r["model_id"],
            "config_block": r.get("config_block"),
            "max_num_seqs": r["max_num_seqs"],
            "input_len": r.get("input_len"),
            "output_len": r.get("output_len"),
            "repeat_idx": r.get("repeat_idx"),
            "num_gpus": gpus,
            "activated_params_billions": r["activated_params_billions"],
            "total_params_billions": r.get("total_params_billions"),
            "avg_batch_size": r.get("avg_batch_size"),
            "steady_state_energy_joules": r["steady_state_energy_joules"],
            "steady_state_duration_seconds": r.get("steady_state_duration_seconds"),
            "window_output_tokens": tokens,
            "window_prompt_tokens": r.get("window_prompt_tokens"),
            "energy_per_token_joules": r.get("energy_per_token_joules"),
            "energy_per_input_token_joules": r.get("energy_per_input_token_joules"),
            "measured_gpu_energy_wh": wh,
            "ecologits_gpu_energy_wh": eco,
            "measured_over_ecologits": wh / eco if eco else None,
            "like_for_like": r["max_num_seqs"] == ECOLOGITS_BATCH,
            "comparable": r.get("config_block") in DECODE_BLOCKS,
        })
    return rows


def _rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def fit_ecologits_form(rows: list[dict]) -> dict:
    """Fit wh_per_token_per_gpu = alpha*exp(beta*B)*P + gamma on batch/output rows.

    `rows` are record dicts or summary rows (both carry the fields used).
    """
    use = [
        r for r in rows
        if r.get("config_block") in DECODE_BLOCKS and r.get("energy_per_token_joules")
        and r.get("num_gpus")
    ]
    B = np.array([r.get("avg_batch_size") or r["max_num_seqs"] for r in use], dtype=float)
    P = np.array([r["activated_params_billions"] for r in use], dtype=float)
    y = np.array([r["energy_per_token_joules"] / 3600.0 / r["num_gpus"] for r in use])
    n = len(use)
    n_models = len(set(P.tolist()))
    out: dict = {
        "n": n, "n_models": n_models, "identifiable": False, "single_model": n_models == 1,
        "stock": {"alpha": _llm.GPU_ENERGY_ALPHA, "beta": _llm.GPU_ENERGY_BETA,
                  "gamma": _llm.GPU_ENERGY_GAMMA},
    }
    if n < 3:
        out["reason"] = f"n={n} < 3"
        return out

    def f_multi(X, alpha, beta, gamma):
        b, p = X
        return alpha * np.exp(beta * b) * p + gamma

    def f_single(b, alpha_eff, beta, gamma):
        return alpha_eff * np.exp(beta * b) + gamma

    try:
        if n_models == 1:
            p0 = [_llm.GPU_ENERGY_ALPHA * float(P[0]), _llm.GPU_ENERGY_BETA, _llm.GPU_ENERGY_GAMMA]
            popt, _ = curve_fit(f_single, B, y, p0=p0, maxfev=20000)
            out.update(alpha_eff=float(popt[0]), alpha=float(popt[0]) / float(P[0]),
                       beta=float(popt[1]), gamma=float(popt[2]),
                       rmse=_rmse(y, f_single(B, *popt)), label="single-model",
                       reason="single model: P is constant, alpha is not separable from "
                              "gamma/beta; alpha_eff = alpha*P reported")
            return out
        p0 = [_llm.GPU_ENERGY_ALPHA, _llm.GPU_ENERGY_BETA, _llm.GPU_ENERGY_GAMMA]
        popt, pcov = curve_fit(f_multi, (B, P), y, p0=p0, maxfev=20000)
        if not np.all(np.isfinite(pcov)):
            out["reason"] = "covariance not finite; parameters not identifiable"
            out.update(alpha=float(popt[0]), beta=float(popt[1]), gamma=float(popt[2]))
            return out
        out.update(alpha=float(popt[0]), beta=float(popt[1]), gamma=float(popt[2]),
                   rmse=_rmse(y, f_multi((B, P), *popt)), identifiable=True)
    except (RuntimeError, ValueError) as e:
        out["reason"] = f"fit failed: {e}"
    return out


def fit_prefill(rows: list[dict]) -> dict:
    """Least squares E = a*T_in + b*T_out + c*duration over input/output/batch rows
    (the prefill block only feeds the median J/input-token)."""
    prefill_j = [
        r["energy_per_input_token_joules"] for r in rows
        if r.get("config_block") == "prefill" and r.get("energy_per_input_token_joules")
    ]
    med = float(np.median(prefill_j)) if prefill_j else None
    use = [
        r for r in rows
        if r.get("config_block") in PREFILL_BLOCKS
        and r.get("window_prompt_tokens") is not None
        and _out_tokens(r) is not None
        and r.get("steady_state_duration_seconds") is not None
        and r.get("steady_state_energy_joules") is not None
    ]
    out: dict = {"n": len(use), "median_j_per_input_token_prefill_block": med,
                 "identifiable": False}
    if len(use) < 3:
        out["reason"] = f"n={len(use)} < 3"
        return out
    X = np.array([[r["window_prompt_tokens"], _out_tokens(r),
                   r["steady_state_duration_seconds"]] for r in use], dtype=float)
    y = np.array([r["steady_state_energy_joules"] for r in use], dtype=float)
    coef, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    out.update(a=float(coef[0]), b=float(coef[1]), c=float(coef[2]), rmse=_rmse(y, X @ coef))
    reasons = []
    Xs = X / np.linalg.norm(X, axis=0)
    cond = float(np.linalg.cond(Xs))
    out["condition_number_scaled"] = cond
    if rank < 3 or cond > 1e3:
        reasons.append(f"ill-conditioned design (scaled cond={cond:.3g})")
    if len({r["config_block"] for r in use}) < 2:
        reasons.append("fewer than 2 distinct config_blocks")
    if coef[0] < 0 or coef[1] < 0:
        reasons.append("negative a or b")
    out["identifiable"] = not reasons
    if reasons:
        out["reason"] = "; ".join(reasons)
    return out


def _bundled_model_names() -> set[tuple[str, str]]:
    path = Path(_llm.__file__).resolve().parents[1] / "data" / "models.json"
    data = json.loads(path.read_text())
    return {(m["provider"], m["name"]) for m in data["models"]}


def missing_models(records: list[dict]) -> list[dict]:
    known = _bundled_model_names()
    seen: dict[str, dict] = {}
    for r in records:
        if r.get("status") != "ok" or r["model_id"] in seen:
            continue
        if ("huggingface_hub", r["model_id"]) in known:
            continue
        if r.get("architecture") == "moe":
            arch = {"type": "moe", "parameters": {
                "total": r["total_params_billions"], "active": r["activated_params_billions"]}}
        else:
            arch = {"type": r.get("architecture") or "dense",
                    "parameters": r["total_params_billions"]}
        seen[r["model_id"]] = {
            "type": "model", "provider": "huggingface_hub", "name": r["model_id"],
            "architecture": arch, "warnings": None,
        }
    return list(seen.values())


def load_records(results_dir: Path) -> list[dict]:
    records: list[dict] = []
    for d in sorted(Path(results_dir).iterdir()):
        if not d.is_dir():
            continue
        re_p, p = d / "records.recomputed.jsonl", d / "records.jsonl"
        src = re_p if re_p.exists() else p if p.exists() else None
        if src is None:
            continue
        lines = [json.loads(x) for x in src.read_text().splitlines() if x.strip()]
        records.extend(latest_by_key(lines))
    return records


def write_outputs(records: list[dict], out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = summarize(records)
    if rows:
        with open(out_dir / "summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    else:
        (out_dir / "summary.csv").write_text("")
    fit = {"ecologits_form": fit_ecologits_form(rows), "prefill": fit_prefill(rows)}
    (out_dir / "fit.json").write_text(json.dumps(fit, indent=2) + "\n")
    (out_dir / "models.json").write_text(
        json.dumps(missing_models(records), indent=2) + "\n")
    return {"rows": rows, "fit": fit}
