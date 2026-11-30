"""Production wiring of the sweep orchestrator, shared by the CLI and the Modal app."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

from .config import Sweep


def run_real_sweep(
    sweep: Sweep,
    out_dir: Path,
    facility_path: Path | None,
    on_record: Callable[[], None] | None = None,
    repo_root: Path | None = None,
    redo: set[str] | None = None,
) -> Path:
    """Run a sweep with the real NVML reader, vLLM server, load client and CodeCarbon.

    `on_record` is called whenever records.jsonl may have changed (used by Modal to
    commit its results Volume); it is polled from a watcher thread and once at the end.
    """
    from . import load
    from .codecarbon_check import CodeCarbonWindow
    from .energy import NvmlReader
    from .metrics import MetricsPoller
    from .orchestrator import REPO_ROOT, run_sweep
    from .server import VllmServer

    out_dir = Path(out_dir)
    sweep_dir = out_dir / sweep.name
    server_log = sweep_dir / "raw" / "vllm-server.log"

    def server_factory(model_id, revision, args, max_num_seqs):
        return VllmServer(model_id, revision, args, max_num_seqs, log_path=server_log,
                          env=sweep.vllm_env)

    watcher = _RecordWatcher(sweep_dir, on_record) if on_record else None
    if watcher:
        watcher.start()
    try:
        return run_sweep(
            sweep,
            out_dir,
            reader=NvmlReader(),
            server_factory=server_factory,
            load_fn=load.run_sized,
            calibrate_fn=load.calibrate,
            poller_factory=MetricsPoller,
            cc_factory=CodeCarbonWindow,
            facility_path=Path(facility_path) if facility_path else None,
            repo_root=Path(repo_root) if repo_root is not None else REPO_ROOT,
            redo=redo,
        )
    finally:
        if watcher:
            watcher.stop()


class _RecordWatcher:
    """Calls `callback` whenever anything under `root` changed (poll every few seconds).

    Change = different (file count, total size, max mtime) over the tree. State is
    only advanced after the callback succeeds, so a failed commit is retried.
    """

    def __init__(self, root: Path, callback: Callable[[], None], interval: float = 5.0):
        import threading

        self._root, self._cb, self._interval = Path(root), callback, interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._last: tuple | None = None

    def _signature(self) -> tuple:
        n = size = 0
        mtime = 0.0
        for p in self._root.rglob("*"):
            try:
                st = p.stat()
            except OSError:
                continue
            if p.is_file():
                n += 1
                size += st.st_size
                mtime = max(mtime, st.st_mtime)
        return (n, size, mtime)

    def _tick(self) -> None:
        sig = self._signature()
        if sig == self._last:
            return
        try:
            self._cb()
        except Exception:
            logging.warning("results commit failed; will retry", exc_info=True)
            return
        self._last = sig

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            self._tick()

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=30)
        self._tick()
