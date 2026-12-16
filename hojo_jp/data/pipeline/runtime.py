"""Process-level runtime settings: compute device, CPU threads and CUDA memory.

Why this exists: on Vast.ai the container is limited to e.g. 32 CPUs by a cgroup quota,
but torch and onnxruntime size their thread pools from the *host* core count (often 64 to
256). Every small op then spins far more threads than there are CPUs: the 2026-12-16
benchmark showed 3100 % CPU with resampling, loudness and trimming each taking 30-40x
longer than on a Mac. :func:`configure_threads` sizes the pools from the cgroup quota and
the number of worker processes sharing the machine.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import torch
from loguru import logger

__all__ = [
    "DEVICES",
    "available_cpus",
    "configure_cuda_memory",
    "configure_threads",
    "cpu_threads",
    "resolve_device",
    "threads_per_worker",
]

DEVICES = ("auto", "cpu", "cuda", "mps")

# Threads chosen by configure_threads (None until it runs). onnxruntime sessions created
# later read it so that they do not default to the host core count.
_CPU_THREADS: int | None = None


def resolve_device(name: str) -> torch.device:
    """``auto`` -> ``cuda`` when available, else ``cpu`` (MPS only when asked for)."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name in ("cpu", "cuda", "mps"):
        return torch.device(name)
    raise ValueError(f"unknown device {name!r}; expected one of {DEVICES}")


def _cgroup_cpu_limit(root: Path = Path("/sys/fs/cgroup")) -> float | None:
    """CPU quota of this cgroup in CPUs (v2 ``cpu.max`` or v1 ``cfs_quota/period``)."""
    try:
        v2 = root / "cpu.max"
        if v2.is_file():
            quota, period = v2.read_text().split()[:2]
            if quota != "max" and int(period) > 0:
                return int(quota) / int(period)
            return None
        q = root / "cpu" / "cpu.cfs_quota_us"
        p = root / "cpu" / "cpu.cfs_period_us"
        if q.is_file() and p.is_file():
            quota_us, period_us = int(q.read_text()), int(p.read_text())
            if quota_us > 0 and period_us > 0:
                return quota_us / period_us
    except (OSError, ValueError):
        return None
    return None


def available_cpus(cgroup_root: Path = Path("/sys/fs/cgroup")) -> int:
    """CPUs this process may really use: affinity mask, capped by the cgroup quota."""
    try:
        n = len(os.sched_getaffinity(0))  # type: ignore[attr-defined,unused-ignore]
    except AttributeError:  # macOS
        n = os.cpu_count() or 1
    limit = _cgroup_cpu_limit(cgroup_root)
    if limit is not None:
        n = min(n, max(1, math.floor(limit)))
    return max(1, n)


def threads_per_worker(num_workers: int = 1, cpus: int | None = None) -> int:
    """Intra-op threads for one of ``num_workers`` processes sharing the machine."""
    total = available_cpus() if cpus is None else int(cpus)
    return max(1, total // max(1, int(num_workers)))


def configure_threads(num_threads: int | str | None = "auto", num_workers: int = 1) -> int:
    """Set torch's thread pools (and the default for onnxruntime sessions created later).

    ``num_threads``: ``"auto"``/``None``/``0`` -> :func:`threads_per_worker`, else the number.
    Returns the number of intra-op threads.
    """
    global _CPU_THREADS
    if num_threads in (None, "auto", 0, "0"):
        n = threads_per_worker(num_workers)
    else:
        n = max(1, int(num_threads))
    torch.set_num_threads(n)
    try:
        # Only settable before the first parallel region; harmless if it is too late.
        torch.set_num_interop_threads(max(1, min(4, n)))
    except RuntimeError:
        pass
    _CPU_THREADS = n
    logger.info(
        "runtime: {} intra-op threads (available cpus {}, workers {})",
        n,
        available_cpus(),
        num_workers,
    )
    return n


def cpu_threads(default: int = 0) -> int:
    """Threads chosen by :func:`configure_threads`, or ``default`` if it has not run."""
    return _CPU_THREADS if _CPU_THREADS is not None else default


def configure_cuda_memory(fraction: float | None) -> dict[str, Any]:
    """Cap this process's share of GPU memory (several workers on one GPU).

    With a cap, a stage that asks for too much gets ``torch.cuda.OutOfMemoryError`` in its
    own process (the VAE then splits its batch) instead of starving the other workers.
    """
    info: dict[str, Any] = {"cuda": torch.cuda.is_available(), "memory_fraction": None}
    if fraction is None or not torch.cuda.is_available():
        return info
    frac = float(fraction)
    if not 0.0 < frac <= 1.0:
        raise ValueError(f"cuda_memory_fraction must be in (0, 1], got {fraction}")
    torch.cuda.set_per_process_memory_fraction(frac)
    info["memory_fraction"] = frac
    logger.info("runtime: CUDA memory capped at {:.0%} of the device", frac)
    return info
