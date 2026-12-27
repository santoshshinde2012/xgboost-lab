"""What the numbers were measured on."""

import os
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

THREADS = min(4, os.cpu_count() or 1)
LIBRARIES = ("xgboost", "scikit-learn", "lightgbm", "catboost", "numpy", "pandas")


def describe_machine() -> dict[str, object]:
    return {"cpu": _cpu_name(), "threads_used": THREADS, "os": platform.system(),
            "python": platform.python_version(), **{name: version(name) for name in LIBRARIES}}


def _cpu_name() -> str:
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                          text=True).strip()
            if out:
                return out
        except OSError:
            pass
    return platform.processor() or platform.machine()
