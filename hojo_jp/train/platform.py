"""Device abstraction. Every CUDA / MPS specific call in the trainer goes through here."""

from __future__ import annotations

import random
import sys
from typing import Any

import numpy as np
import torch


def _mps_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def select_device(name: str = "auto", local_rank: int | None = None) -> torch.device:
    """``auto`` picks cuda (``cuda:local_rank``) > mps > cpu."""
    name = name.strip().lower()
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda", local_rank or 0)
        if _mps_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device 'cuda' requested but CUDA is not available")
        if device.index is None:
            device = torch.device("cuda", local_rank or 0)
    elif device.type == "mps" and not _mps_available():
        raise RuntimeError("device 'mps' requested but MPS is not available")
    return device


def is_cuda(device: torch.device) -> bool:
    return device.type == "cuda"


def supports_fused_adamw(device: torch.device) -> bool:
    # The official create_optimizer hard-codes fused=True; only rely on it on CUDA.
    return is_cuda(device)


def configure_backends(device: torch.device, allow_tf32: bool) -> None:
    if is_cuda(device):
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        torch.backends.cudnn.enabled = True


def synchronize(device: torch.device) -> None:
    if is_cuda(device):
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def reset_peak_memory(device: torch.device) -> None:
    if is_cuda(device):
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory_bytes(device: torch.device) -> int | None:
    """CUDA: peak allocated. MPS: driver allocated. CPU: process max RSS (None if unknown)."""
    if is_cuda(device):
        return int(torch.cuda.max_memory_allocated(device))
    if device.type == "mps":
        return int(torch.mps.driver_allocated_memory())
    try:
        import resource
    except ImportError:  # Windows
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def default_pin_memory(device: torch.device) -> bool:
    return is_cuda(device)


def ddp_backend(device: torch.device) -> str:
    return "nccl" if is_cuda(device) else "gloo"


def autocast_available(device: torch.device) -> bool:
    return bool(torch.amp.autocast_mode.is_autocast_available(device.type))


def bf16_supported(device: torch.device) -> bool:
    if is_cuda(device):
        return bool(torch.cuda.is_bf16_supported())
    return True


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)  # also seeds every CUDA / MPS device


def get_rng_state(device: torch.device) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if is_cuda(device):
        state["cuda"] = torch.cuda.get_rng_state_all()
    elif device.type == "mps":
        state["mps"] = torch.mps.get_rng_state()
    return state


def set_rng_state(state: dict[str, Any], device: torch.device) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if is_cuda(device) and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])
    elif device.type == "mps" and "mps" in state:
        torch.mps.set_rng_state(state["mps"])
