"""Conservative inference limits for Apple Silicon. No persistent system changes."""

import platform
import shutil
import time
from pathlib import Path

GIB = 1024**3


def check(thermal, available, elapsed, used):
    if thermal != 0:
        raise RuntimeError("Mac is above nominal thermal state. Stop and let it cool.")
    if available < 4 * GIB:
        raise RuntimeError(
            "Less than 4 GiB available. Close other apps and retry later."
        )
    if elapsed >= 180:
        raise RuntimeError("Reached the three-minute inference budget.")
    if used >= 3 * GIB:
        raise RuntimeError("Metal driver allocation reached 3 GiB.")


def preflight():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("This launcher needs native Apple Silicon macOS.")
    if shutil.disk_usage(Path.cwd()).free < 10 * GIB:
        raise RuntimeError("Keep at least 10 GiB free.")


class Guard:
    def __init__(self):
        preflight()
        import psutil
        import torch
        from Foundation import NSProcessInfo

        self.info = NSProcessInfo.processInfo()
        self.mem = psutil.virtual_memory
        self.mps = torch.mps
        if not torch.backends.mps.is_available():
            raise RuntimeError("Metal unavailable in this PyTorch build.")
        self.mps.set_per_process_memory_fraction(
            min(0.35, 3 * GIB / self.mps.recommended_max_memory())
        )
        self.peak = 0
        self.start = time.monotonic()
        self()

    def __call__(self):
        used = self.mps.driver_allocated_memory()
        self.peak = max(self.peak, used)
        check(
            self.info.thermalState(),
            self.mem().available,
            time.monotonic() - self.start,
            used,
        )
