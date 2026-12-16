from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from hojo_jp.train import platform


def test_explicit_cpu() -> None:
    assert platform.select_device("cpu").type == "cpu"


def test_auto_prefers_cuda_then_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(platform, "_mps_available", lambda: False)
    assert platform.select_device("auto").type == "cpu"
    monkeypatch.setattr(platform, "_mps_available", lambda: True)
    assert platform.select_device("auto").type == "mps"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert platform.select_device("auto", local_rank=1) == torch.device("cuda", 1)


def test_unavailable_cuda_is_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError):
        platform.select_device("cuda")


def test_fused_adamw_only_on_cuda() -> None:
    assert platform.supports_fused_adamw(torch.device("cpu")) is False
    assert platform.supports_fused_adamw(torch.device("mps")) is False
    assert platform.supports_fused_adamw(torch.device("cuda", 0)) is True


def test_cpu_helpers_are_noops() -> None:
    dev = torch.device("cpu")
    platform.configure_backends(dev, allow_tf32=True)
    platform.synchronize(dev)
    platform.reset_peak_memory(dev)
    assert platform.default_pin_memory(dev) is False
    assert platform.ddp_backend(dev) == "gloo"
    assert platform.ddp_backend(torch.device("cuda", 0)) == "nccl"
    mem = platform.peak_memory_bytes(dev)
    assert mem is None or mem > 0


def test_rng_state_roundtrip() -> None:
    dev = torch.device("cpu")
    platform.seed_everything(3)
    state = platform.get_rng_state(dev)
    a = (random.random(), float(np.random.rand()), torch.rand(2))
    platform.set_rng_state(state, dev)
    b = (random.random(), float(np.random.rand()), torch.rand(2))
    assert a[0] == b[0] and a[1] == b[1] and torch.equal(a[2], b[2])
