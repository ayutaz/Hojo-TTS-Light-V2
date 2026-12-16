"""Compute precision (autocast / GradScaler) and weight dtypes (fp32 master weights)."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import dataclass

import torch
from loguru import logger
from torch import nn

from hojo_jp.train import platform
from hojo_jp.train.config import PrecisionConfig

_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
LOW_PRECISION = (torch.bfloat16, torch.float16)


@dataclass(frozen=True)
class PrecisionPolicy:
    mode: str
    device: torch.device
    autocast_dtype: torch.dtype | None
    use_scaler: bool
    init_scale: float = 2.0**16

    @contextlib.contextmanager
    def autocast(self) -> Iterator[None]:
        if self.autocast_dtype is None:
            yield
            return
        with torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype):
            yield

    def make_scaler(self) -> torch.amp.GradScaler:
        return torch.amp.GradScaler(
            self.device.type, init_scale=self.init_scale, enabled=self.use_scaler
        )


def make_policy(cfg: PrecisionConfig, device: torch.device) -> PrecisionPolicy:
    if cfg.mode == "fp32":
        return PrecisionPolicy("fp32", device, None, False)
    if not platform.autocast_available(device):
        raise ValueError(f"autocast is not available on {device.type}; use precision.mode=fp32")
    if cfg.mode == "bf16" and not platform.bf16_supported(device):
        raise ValueError(f"bf16 is not supported on {device}; use fp16 or fp32")
    dtype = _DTYPES[cfg.mode]
    return PrecisionPolicy(cfg.mode, device, dtype, cfg.mode == "fp16", cfg.fp16_init_scale)


def apply_param_dtypes(model: nn.Module, cfg: PrecisionConfig) -> dict[str, int]:
    """Casts the model (``model_dtype``) then promotes trainable weights (``master_dtype``).

    Must run after requires_grad is decided and before the optimizer is built.
    Frozen weights keep their dtype (they are never updated by the optimizer).
    """
    if cfg.model_dtype != "keep":
        model.to(_DTYPES[cfg.model_dtype])
    upcast = 0
    if cfg.master_dtype == "fp32":
        for p in model.parameters():
            if p.requires_grad and p.dtype in LOW_PRECISION:
                p.data = p.data.to(torch.float32)
                upcast += 1
    return {"upcast_params": upcast}


def low_precision_trainable(model: nn.Module) -> list[str]:
    return [n for n, p in model.named_parameters() if p.requires_grad and p.dtype in LOW_PRECISION]


def warn_low_precision_trainable(model: nn.Module) -> list[str]:
    names = low_precision_trainable(model)
    if names:
        logger.warning(
            "{} trainable parameters are bf16/fp16 and will be updated in low precision "
            "(CuteTTS-jp R-020: most AdamW updates get rounded away). First: {}. "
            "Use precision.master_dtype=fp32.",
            len(names),
            names[:5],
        )
    return names
