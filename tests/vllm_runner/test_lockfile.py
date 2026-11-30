import re
from pathlib import Path

LOCK = Path(__file__).parents[2] / "requirements/vllm-runner.lock.txt"


def _pins() -> dict[str, str]:
    pins = {}
    for line in LOCK.read_text().splitlines():
        m = re.match(r"^([A-Za-z0-9_.-]+)==([^\s;]+)", line)
        if m:
            pins[m.group(1).lower().replace("_", "-")] = m.group(2)
    return pins


def test_key_packages_are_pinned_exactly():
    pins = _pins()
    for name in ("pydantic", "numpy", "nvidia-ml-py"):
        assert name in pins, f"{name} must be pinned with =="


def test_pydantic_is_not_the_post_cutoff_release():
    # 2.14.4 was uploaded after the 2026-11-12 cutoff
    assert _pins()["pydantic"] != "2.14.4"
