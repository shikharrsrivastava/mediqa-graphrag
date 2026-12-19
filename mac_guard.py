"""Adaptive inference batches for Apple Silicon. No persistent system changes."""

import platform
import shutil
from pathlib import Path

GIB = 1024**3


def check(thermal, available):
    if thermal not in (0, 1):
        raise RuntimeError(
            "Mac thermal warning. Let the computer cool before resuming."
        )
    if available < GIB:
        raise RuntimeError(
            "Very little memory available. Close other apps before resuming."
        )
    if thermal == 1 or available < 2 * GIB:
        return 4
    return 12 if available < 4 * GIB else 24


def batches(items, guard, default=24):
    i = 0
    while i < len(items):
        size = guard() if guard else None
        take = min(default, size or default)
        yield items[i : i + take]
        i += take
        if guard:
            guard()


def preflight():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("This launcher needs native Apple Silicon macOS.")
    if shutil.disk_usage(Path.cwd()).free < 5 * GIB:
        raise RuntimeError("Keep at least 5 GiB free.")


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
        self.peak = 0
        self()

    def __call__(self):
        self.peak = max(self.peak, self.mps.driver_allocated_memory())
        return check(self.info.thermalState(), self.mem().available)
