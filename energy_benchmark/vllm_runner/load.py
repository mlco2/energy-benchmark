"""Load client wrapping `vllm bench serve` (flag names verified against vLLM v0.33.0)."""

import json
import math
import statistics
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .config import Config

CALIB_FACTOR = 2  # calibration uses 2 x concurrency prompts
TARGET_S = 90.0
PREFILL_TARGET_S = 120.0
MAX_PROMPTS = 20000  # hard cap on measured-run prompts


@dataclass
class RequestResult:
    input_len: int
    output_len: int
    ttft_s: float
    itl_s: list[float]
    latency_s: float
    success: bool


@dataclass
class Calibration:
    num_prompts: int
    calib_n: int
    calib_s: float
    t_req_s: float
    t_req_source: str  # "per_request" | "fallback"
    sizing_reason: str  # "rate" | "wave_floor" | "cap"
    target_s: float = TARGET_S


def _count_prompts(path: str) -> int:
    with open(path) as f:
        return sum(1 for line in f if line.strip())


def build_bench_cmd(
    cfg: Config,
    model_id: str,
    base_url: str,
    num_prompts: int,
    result_path: Path,
    prompts_path: str | None,
) -> list[str]:
    result_path = Path(result_path)
    cmd = [
        "vllm", "bench", "serve",
        "--model", model_id,
        "--base-url", base_url,
        "--num-prompts", str(num_prompts),
        "--max-concurrency", str(cfg.concurrency),
        "--request-rate", "inf",
        "--seed", "0",
        "--save-result", "--save-detailed",
        "--result-dir", str(result_path.parent),
        "--result-filename", result_path.name,
    ]  # fmt: skip
    if cfg.dataset == "random":
        cmd += [
            "--backend", "openai",
            "--endpoint", "/v1/completions",
            "--dataset-name", "random",
            "--random-input-len", str(cfg.input_len),
            "--random-output-len", str(cfg.output_len),
            "--ignore-eos",
        ]  # fmt: skip
    else:
        if prompts_path is None:
            raise ValueError("realistic config requires prompts_path")
        # Never reuse a prompt within a run (a repeat would be a prefix-cache hit):
        # cap at the file's prompt count and forbid oversampling.
        num_prompts = min(num_prompts, _count_prompts(prompts_path))
        cmd[cmd.index("--num-prompts") + 1] = str(num_prompts)
        cmd += [
            "--no-oversample",
            "--backend", "openai-chat",
            "--endpoint", "/v1/chat/completions",
            "--dataset-name", "custom",
            "--dataset-path", prompts_path,
            "--custom-output-len", str(cfg.output_len),
            # chat endpoint applies the template server-side; avoid double templating
            "--skip-chat-template",
        ]  # fmt: skip
    return cmd


def size_requests(calib_n: int, calib_s: float, target_s: float = TARGET_S, cap: int = MAX_PROMPTS) -> int:
    return min(cap, math.ceil(calib_n * target_s / calib_s))


def size_requests_floored(
    calib_n: int,
    calib_s: float,
    t_req_s: float,
    concurrency: int,
    max_num_seqs: int,
    target_s: float = TARGET_S,
    cap: int = MAX_PROMPTS,
    output_len: int | None = None,
) -> tuple[int, str]:
    """Rate sizing with a wave floor (R16); returns (num_prompts, reason).

    reason is "rate", "wave_floor", or "cap" (the cap, e.g. prompts-file size, is below
    max(rate, floor) and wins). The client keeps `concurrency` requests in flight, so
    saturation lasts about (N - concurrency)/B * T_req; the floor guarantees one extra
    full wave plus ~target_s of queued work. R18: output_len == 1 (prefill block) has
    t_req ~ ttft, so the floor is meaningless there and only rate sizing applies.
    """
    sized = math.ceil(calib_n * target_s / calib_s)
    n_min = 0
    if output_len != 1:
        n_min = math.ceil(concurrency + max_num_seqs * max(1.0, target_s / max(t_req_s, 1e-3)))
    wanted = max(sized, n_min)
    if cap < wanted:
        return cap, "cap"
    return wanted, "wave_floor" if n_min > sized else "rate"


def compute_t_req(
    bench_path: Path, calib_n: int, calib_s: float, concurrency: int
) -> tuple[float, str]:
    """Median per-request lifetime (ttft + sum itl) over successful requests.

    Falls back to calib_s * concurrency / calib_n (source "fallback") when per-request
    data is missing or has no successful request.
    """
    try:
        ok = [r for r in parse_bench_result(bench_path) if r.success]
    except (OSError, ValueError, KeyError, TypeError):
        ok = []
    if ok:
        return statistics.median(r.ttft_s + sum(r.itl_s) for r in ok), "per_request"
    return calib_s * concurrency / calib_n, "fallback"


def parse_bench_result(path: Path) -> list[RequestResult]:
    d = json.loads(Path(path).read_text())
    errors = d.get("errors") or [""] * len(d["input_lens"])
    return [
        RequestResult(
            input_len=int(il),
            output_len=int(ol),
            ttft_s=float(tt),
            itl_s=[float(x) for x in itl],
            latency_s=float(lat),
            success=(not err) and ol > 0,
        )
        for il, ol, tt, itl, lat, err in zip(
            d["input_lens"], d["output_lens"], d["ttfts"], d["itls"], d["latencies"], errors
        )
    ]


def _run(cmd: list[str], runner) -> None:
    proc = runner(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stderr or "")[-2000:]
        raise RuntimeError(f"vllm bench serve failed (exit {proc.returncode}): {tail}")


def calibrate(
    cfg: Config,
    model_id: str,
    base_url: str,
    out_dir: Path,
    prompts_path: str | None = None,
    runner=subprocess.run,
) -> Calibration:
    """Short calibration pass (also warms the server); returns the sizing decision."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    calib_n = CALIB_FACTOR * cfg.concurrency
    calib_path = out_dir / f"{cfg.key}-calib.json"
    _run(build_bench_cmd(cfg, model_id, base_url, calib_n, calib_path, prompts_path), runner)
    calib_s = max(float(json.loads(calib_path.read_text())["duration"]), 1e-3)
    t_req_s, source = compute_t_req(calib_path, calib_n, calib_s, cfg.concurrency)
    cap = MAX_PROMPTS
    if cfg.dataset != "random" and prompts_path is not None:
        cap = min(cap, _count_prompts(prompts_path))  # --no-oversample: never reuse a prompt
    # R19: prefill (o=1) windows came out at 58.6 s at 90 s sizing; aim for 120 s.
    target_s = PREFILL_TARGET_S if cfg.output_len == 1 else TARGET_S
    n, reason = size_requests_floored(
        calib_n, calib_s, t_req_s, cfg.concurrency, cfg.max_num_seqs, target_s=target_s,
        cap=cap, output_len=cfg.output_len,
    )
    return Calibration(n, calib_n, calib_s, t_req_s, source, reason, target_s)


def run_sized(
    cfg: Config,
    model_id: str,
    base_url: str,
    out_dir: Path,
    num_prompts: int,
    prompts_path: str | None = None,
    runner=subprocess.run,
) -> list[RequestResult]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{cfg.key}.json"
    _run(build_bench_cmd(cfg, model_id, base_url, num_prompts, path, prompts_path), runner)
    return parse_bench_result(path)


def run_load(
    cfg: Config,
    model_id: str,
    base_url: str,
    out_dir: Path,
    prompts_path: str | None = None,
    runner=subprocess.run,
) -> list[RequestResult]:
    cal = calibrate(cfg, model_id, base_url, out_dir, prompts_path, runner)
    return run_sized(cfg, model_id, base_url, out_dir, cal.num_prompts, prompts_path, runner)
