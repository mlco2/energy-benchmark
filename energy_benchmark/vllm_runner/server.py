"""vLLM server wrapper: start `vllm serve`, wait for health, stop cleanly."""
from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path

import requests

HEALTH_TIMEOUT_S = 1800.0
STOP_WAIT_S = 30.0


class VllmServer:
    def __init__(
        self,
        model_id: str,
        revision: str,
        args: list[str],
        max_num_seqs: int,
        port: int = 8000,
        popen=subprocess.Popen,
        get=requests.get,
        sleep=time.sleep,
        clock=time.monotonic,
        killpg=os.killpg,
        log_path: Path | None = None,
        health_timeout_s: float = HEALTH_TIMEOUT_S,
        stop_wait_s: float = STOP_WAIT_S,
        env: dict[str, str] | None = None,
    ) -> None:
        self._env = dict(env or {})
        self.model_id = model_id
        self.revision = revision
        self.max_num_seqs = max_num_seqs
        self.port = port
        self._popen = popen
        self._get = get
        self._sleep = sleep
        self._clock = clock
        self._killpg = killpg
        self._pgid: int | None = None
        self._log_path = Path(log_path) if log_path else None
        self._health_timeout_s = health_timeout_s
        self._stop_wait_s = stop_wait_s
        self._proc = None
        self._log = None
        self.command = [
            "vllm", "serve", model_id,
            "--revision", revision,
            "--max-num-seqs", str(max_num_seqs),
            "--port", str(port),
            *args,
        ]

    @property
    def base_url(self) -> str:
        return f"http://localhost:{self.port}"

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def returncode(self) -> int | None:
        return None if self._proc is None else self._proc.poll()

    def _signal_group(self, sig) -> None:
        """Signal the whole process group so EngineCore children die with the parent."""
        if self._pgid is None:
            return
        try:
            self._killpg(self._pgid, sig)
        except ProcessLookupError:
            pass

    def version(self) -> str | None:
        try:
            resp = self._get(f"{self.base_url}/version", timeout=5)
            resp.raise_for_status()
            return resp.json()["version"]
        except Exception:
            return None

    def _wait_healthy(self) -> None:
        deadline = self._clock() + self._health_timeout_s
        while True:
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"vllm serve exited with code {self._proc.returncode} before becoming healthy"
                )
            try:
                if self._get(f"{self.base_url}/health", timeout=5).status_code == 200:
                    return
            except Exception:
                pass
            if self._clock() >= deadline:
                raise RuntimeError(
                    f"vllm server not healthy after {self._health_timeout_s:.0f}s"
                )
            self._sleep(2.0)

    def start(self) -> None:
        if self._log_path is not None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = open(self._log_path, "ab")
            out = self._log
        else:
            out = subprocess.DEVNULL
        try:
            self._proc = self._popen(
                self.command, stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                # dev mode exposes POST /reset_prefix_cache (vllm/entrypoints/serve/dev/cache)
                env={**os.environ, **self._env, "VLLM_SERVER_DEV_MODE": "1"},
            )
        except BaseException:
            if self._log is not None:
                self._log.close()
                self._log = None
            raise
        self._pgid = self._proc.pid  # start_new_session: pgid == child pid
        try:
            self._wait_healthy()
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        proc = self._proc
        timed_out = False
        if proc is not None and proc.poll() is None:
            self._signal_group(signal.SIGINT)
            try:
                proc.wait(timeout=self._stop_wait_s)
            except subprocess.TimeoutExpired:
                timed_out = True
        # Always SIGKILL the group: EngineCore children can outlive a crashed or
        # exited parent and keep GPU memory. ProcessLookupError (empty group) is ignored.
        if proc is not None:
            self._signal_group(signal.SIGKILL)
            if timed_out:
                proc.wait()
        if self._log is not None:
            self._log.close()
            self._log = None

    def __enter__(self) -> "VllmServer":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
