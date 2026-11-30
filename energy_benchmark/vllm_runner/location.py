"""Location probe, GPU assertion and facility file loading."""

import os
from collections.abc import Mapping
from pathlib import Path

import requests
import yaml

from energy_benchmark.vllm_runner.energy import GpuReader

IPINFO_URL = "https://ipinfo.io/json"


def probe(env: Mapping[str, str] = os.environ, get=requests.get) -> dict:
    """Collect Modal env and egress identity. Never raises; failures are None."""
    out = {
        "modal_region": env.get("MODAL_REGION"),
        "modal_cloud_provider": env.get("MODAL_CLOUD_PROVIDER"),
        "modal_task_id": env.get("MODAL_TASK_ID"),
        "egress_ip": None,
        "egress_asn": None,
        "egress_rdns": None,
    }
    try:
        resp = get(IPINFO_URL, timeout=5)
        resp.raise_for_status()
        data = resp.json()
        out["egress_ip"] = data.get("ip")
        out["egress_asn"] = data.get("org")
        out["egress_rdns"] = data.get("hostname")
    except Exception:
        pass
    return out


def assert_gpu(reader: GpuReader, expected: str) -> None:
    """Raise RuntimeError if any GPU name differs from the expected one."""
    if reader.count() == 0:
        raise RuntimeError(f"no GPU visible, expected {expected!r}")
    for i in range(reader.count()):
        actual = reader.name(i)
        if actual != expected:
            raise RuntimeError(
                f"GPU {i} is {actual!r}, expected {expected!r}"
            )


def load_facility(path) -> dict:
    with open(Path(path)) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict) or "version" not in data:
        raise ValueError(f"facility file {path} is missing 'version'")
    return data
