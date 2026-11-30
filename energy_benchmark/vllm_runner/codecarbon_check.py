"""CodeCarbon cross-check window (secondary estimate; NVML is the primary source)."""
from __future__ import annotations

KWH_TO_J = 3.6e6


class CodeCarbonWindow:
    def __init__(self, tracker_factory=None) -> None:
        self._factory = tracker_factory
        self._tracker = None

    def _get_tracker(self):
        if self._tracker is None:
            if self._factory is not None:
                self._tracker = self._factory()
            else:
                from codecarbon import EmissionsTracker

                self._tracker = EmissionsTracker(
                    tracking_mode="machine",
                    measure_power_secs=1,
                    save_to_file=False,
                    log_level="error",
                )
        return self._tracker

    def start(self, label: str) -> None:
        self._get_tracker().start_task(label)

    def stop(self) -> dict:
        data = self._get_tracker().stop_task()
        if data is None:
            raise RuntimeError("codecarbon returned no task data")
        return {
            "gpu_energy_J": data.gpu_energy * KWH_TO_J,
            "cpu_energy_J": data.cpu_energy * KWH_TO_J,
            "ram_energy_J": data.ram_energy * KWH_TO_J,
            "modeled": ["cpu", "ram"],
        }
