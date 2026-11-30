"""Modal app: run vLLM energy sweeps on Modal GPUs (eu-north).

    modal run modal_app.py --sweep benchmarks/vllm/pilot-lfm2.5-24b-a2b.yaml --download-only
    modal run modal_app.py --sweep benchmarks/vllm/pilot-lfm2.5-24b-a2b.yaml
    modal run modal_app.py::image_check | bench_help | dump_metrics

Results: records are committed to the `energy-results` Volume by a watcher thread
that commits whenever records.jsonl changes (<=5 s lag), plus a final commit.
"""
import modal

VLLM_DIGEST = "sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e"
NIGHTLY_DIGEST = "sha256:75ea495efc843cad85975d0ac557c82f70e11585c6ef09c3d582b755878ca4b3"
REGION = "eu-north"

# R9: only the runner's direct deps, pinned to requirements/vllm-runner.lock.txt.
# A pin that conflicts with the vLLM image is dropped (see task-9 report).
RUNNER_PINS = [
    "nvidia-ml-py==13.615.71",
    "codecarbon==3.3.2",
    "pydantic==2.14.3",
    "pyyaml==6.0.3",
    "requests==2.34.2",
]

def _vllm_image(tag: str, digest: str) -> modal.Image:
    return (
        modal.Image.from_registry(f"vllm/vllm-openai:{tag}@{digest}")
        .entrypoint([])
        # the vLLM image ships python3 only; Modal's pip_install and our subprocess calls use `python`
        .run_commands("ln -sf $(command -v python3) /usr/local/bin/python")
        .pip_install(*RUNNER_PINS)
        .env({"VLLM_IMAGE_DIGEST": digest, "HF_HOME": "/cache/hf"})
        .add_local_python_source("energy_benchmark", "commands", "utils")
        .add_local_dir("facilities", "/root/facilities")
        # realistic-block prompts; energy_benchmark lives in /root, so the repo root is /root
        .add_local_dir("benchmarks/vllm/prompts", "/root/benchmarks/vllm/prompts")
    )


image = _vllm_image("v0.33.0", VLLM_DIGEST)
# Sweeps with `vllm_image: nightly` only (Inkling-2-Mini needs vLLM >= 0.35, unreleased on 2026-11-27).
# Tag nightly-de7cf7f8cb5dc47d2e65207e0fabbe2c8f0d73b3, linux/amd64 manifest, pushed 2026-11-27.
nightly_image = _vllm_image("nightly-de7cf7f8cb5dc47d2e65207e0fabbe2c8f0d73b3", NIGHTLY_DIGEST)

app = modal.App("energy-benchmark-vllm", image=image)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
results = modal.Volume.from_name("energy-results", create_if_missing=True)
VOLUMES = {"/cache/hf": hf_cache, "/results": results}

MODEL_ID = "LiquidAI/LFM2.5-24B-A2B"
MODEL_REVISION = "3dc4cd09c9a2a99e1e819693e79d3aba5e9bb4f2"


# 4 h: GLM-5.3 (756 GB) and DeepSeek-V4.1-Flash (510 GB) take well over an hour to cache.
@app.function(volumes=VOLUMES, timeout=4 * 3600)
def download(model_id: str, revision: str) -> None:
    from huggingface_hub import snapshot_download

    path = snapshot_download(model_id, revision=revision)
    print("downloaded to", path)
    hf_cache.commit()


def _run_sweep(yaml_text: str, redo: str, facility: str | None) -> str:
    from pathlib import Path

    import yaml

    from energy_benchmark.vllm_runner.config import Sweep
    from energy_benchmark.vllm_runner.wiring import run_real_sweep

    sweep = Sweep.model_validate(yaml.safe_load(yaml_text))
    try:
        records = run_real_sweep(
            sweep,
            Path("/results"),
            Path(facility) if facility else None,
            on_record=results.commit,
            repo_root=Path("/root"),
            redo={k.strip() for k in redo.split(",") if k.strip()} or None,
        )
    finally:
        results.commit()  # also on failure: keep logs and raw artifacts
    return str(records)


@app.function(timeout=6 * 3600, volumes=VOLUMES, region=REGION, max_containers=1)
def sweep_fn(yaml_text: str, redo: str = "") -> str:
    return _run_sweep(yaml_text, redo, "/root/facilities/modal-eu-north.yaml")


@app.function(timeout=6 * 3600, volumes=VOLUMES, max_containers=1)
def sweep_any_region_fn(yaml_text: str, redo: str = "") -> str:
    """Sweeps with `region: null`: any Modal region at list price, no facility block."""
    return _run_sweep(yaml_text, redo, None)


@app.function(image=nightly_image, timeout=6 * 3600, volumes=VOLUMES, max_containers=1)
def sweep_nightly_fn(yaml_text: str, redo: str = "") -> str:
    """Sweeps with `vllm_image: nightly` (any region, no facility block)."""
    return _run_sweep(yaml_text, redo, None)


@app.function(image=nightly_image, timeout=600)
def image_check_nightly() -> None:
    import subprocess

    subprocess.run(["python", "-c", "import vllm, pydantic, requests, yaml, pynvml; "
                    "print('vllm', vllm.__version__, 'pydantic', pydantic.__version__)"], check=True)
    # Inkling-2-Mini support: model architecture and the DSpark speculative method must both be present.
    subprocess.run(["bash", "-c", "d=$(python -c 'import vllm,os;print(os.path.dirname(vllm.__file__))'); "
                    "grep -rn --include=*.py 'Inkling2LoopForConditionalGeneration' $d | head -5"], check=False)


@app.function(timeout=600)
def image_check() -> None:
    import subprocess

    for cmd in (
        ["python", "-c", "import vllm; print(vllm.__version__)"],
        ["pip", "check"],
        ["python", "-c", "import hf_transfer; print('hf_transfer', hf_transfer.__file__)"],
    ):
        p = subprocess.run(cmd, capture_output=True, text=True)
        print("$", " ".join(cmd), "-> exit", p.returncode)
        print(p.stdout + p.stderr)


@app.function(timeout=600)
def bench_help() -> None:
    import subprocess

    p = subprocess.run(["vllm", "bench", "serve", "--help=all"], capture_output=True, text=True)
    print(p.stdout + p.stderr)


@app.function(gpu="H100!", region=REGION, volumes=VOLUMES, timeout=20 * 60)
def dump_metrics(model_id: str = MODEL_ID, revision: str = MODEL_REVISION,
                 trust_remote_code: bool = True) -> dict:
    """Serve the pilot model, send 20 tiny requests, return /metrics + detailed result."""
    import json
    import os
    import signal
    import subprocess
    import time
    from pathlib import Path

    import requests

    cmd = [
        "vllm", "serve", model_id, "--max-model-len", "8192", "--port", "8000",
    ]
    if revision:
        cmd += ["--revision", revision]
    if trust_remote_code:
        cmd += ["--trust-remote-code"]
    log = open("/tmp/serve.log", "wb")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        deadline = time.time() + 12 * 60
        while True:
            if proc.poll() is not None:
                full = Path("/tmp/serve.log").read_text()
                key = [l for l in full.splitlines() if any(
                    k in l for k in ("rchitecture", "ValueError", "Transformers", "transformers", "WARNING", "does not"))]
                return {"error": f"vllm serve exited {proc.returncode}", "log_tail": full[-2500:],
                        "log_head": full[:3000], "log_key_lines": key[:60]}
            try:
                if requests.get("http://localhost:8000/health", timeout=3).status_code == 200:
                    break
            except Exception:
                pass
            if time.time() > deadline:
                return {"error": "health timeout",
                        "log_tail": Path("/tmp/serve.log").read_text()[-4000:]}
            time.sleep(3)
        bench = subprocess.run(
            [
                "vllm", "bench", "serve", "--model", model_id,
                "--base-url", "http://localhost:8000", "--backend", "openai",
                "--endpoint", "/v1/completions", "--dataset-name", "random",
                "--random-input-len", "128", "--random-output-len", "64",
                "--num-prompts", "20", "--max-concurrency", "8", "--ignore-eos",
                "--save-result", "--save-detailed", "--result-dir", "/tmp",
                "--result-filename", "detailed.json",
            ],
            capture_output=True, text=True,
        )
        metrics = requests.get("http://localhost:8000/metrics", timeout=10).text
        out = {
            "metrics": metrics,
            "bench_returncode": bench.returncode,
            "bench_stdout_tail": bench.stdout[-1500:],
            "bench_stderr_tail": bench.stderr[-1500:],
            "serve_log_tail": Path("/tmp/serve.log").read_text()[-1500:],
        }
        p = Path("/tmp/detailed.json")
        if p.exists():
            out["detailed"] = json.loads(p.read_text())
        return out
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


@app.function(timeout=300)
def plan(yaml_text: str) -> dict:
    """Parse the sweep remotely: the local Modal client env has no pyyaml/pydantic."""
    import yaml

    from energy_benchmark.vllm_runner.config import Sweep

    sw = Sweep.model_validate(yaml.safe_load(yaml_text))
    from energy_benchmark.vllm_runner.config import expand_grid

    return {
        "config_keys": [c.key for c, _ in expand_grid(sw)],
        "model_id": sw.model.model_id,
        "revision": sw.model.revision,
        "gpu": sw.gpu if sw.gpu_count == 1 else f"{sw.gpu}:{sw.gpu_count}",
        "region": sw.region,
        "vllm_image": sw.vllm_image,
    }


@app.local_entrypoint()
def main(sweep: str = "", download_only: bool = False, redo: str = ""):
    from pathlib import Path

    if not sweep:
        raise SystemExit("--sweep PATH is required")
    yaml_text = Path(sweep).read_text()
    p = plan.remote(yaml_text)  # cheap CPU call; no GPU, no download yet
    from energy_benchmark.vllm_runner.redo import parse_redo

    try:
        parse_redo(redo, p["config_keys"])  # a typo costs nothing
    except ValueError as exc:
        raise SystemExit(str(exc))
    download.remote(p["model_id"], p["revision"])
    if download_only:
        return
    if p["region"] not in (REGION, None):
        raise SystemExit(f"region {p['region']!r} unsupported: use {REGION!r} or null")
    if p["vllm_image"] == "nightly":
        if p["region"] is not None:
            raise SystemExit("vllm_image: nightly sweeps must use region: null")
        fn = sweep_nightly_fn
    else:
        fn = sweep_fn if p["region"] == REGION else sweep_any_region_fn
    runner = fn.with_options(gpu=p["gpu"])
    print(runner.remote(yaml_text, redo))


@app.local_entrypoint()
def dump(out: str = "dump_metrics.json", model_id: str = MODEL_ID,
         revision: str = MODEL_REVISION, trust_remote_code: bool = True):
    """modal run modal_app.py::dump --out FILE : GPU smoke test saving /metrics + bench JSON."""
    import json

    res = dump_metrics.remote(model_id, revision, trust_remote_code)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print("saved", out, "keys:", list(res))
    if "error" in res:
        print(res["error"], res.get("log_tail", "")[-3000:])
