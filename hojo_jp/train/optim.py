"""AdamW (fused only on CUDA) and warmup + cosine schedule."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch.optim.lr_scheduler import LambdaLR

from hojo_jp.train import platform
from hojo_jp.train.config import OptimConfig, SchedulerConfig


def build_optimizer(
    groups: list[dict[str, Any]], cfg: OptimConfig, device: torch.device
) -> torch.optim.AdamW:
    fused = cfg.fused
    if fused is None:
        fused = platform.supports_fused_adamw(device)
    elif fused and not platform.supports_fused_adamw(device):
        raise ValueError(f"optim.fused=true is only supported on CUDA (device: {device})")
    kwargs: dict[str, Any] = {"lr": cfg.lr, "betas": cfg.betas, "eps": cfg.eps}
    if fused:
        kwargs["fused"] = True
    torch_groups = [{k: v for k, v in g.items() if k != "param_names"} for g in groups]
    return torch.optim.AdamW(torch_groups, **kwargs)


def warmup_steps(cfg: SchedulerConfig, total_steps: int) -> int:
    if cfg.warmup_steps is not None:
        return max(0, int(cfg.warmup_steps))
    return max(0, math.ceil(cfg.warmup_ratio * total_steps))


def lr_factor(step: int, cfg: SchedulerConfig, total_steps: int) -> float:
    """Multiplier on each group's peak lr for the ``step``-th optimizer step (0-based).

    Linear warmup reaches 1.0 at step ``warmup-1`` (no wasted lr=0 step), then cosine decay
    to ``min_lr_ratio`` at ``total_steps``.
    """
    warm = warmup_steps(cfg, total_steps)
    if step < warm:
        return (step + 1) / warm
    if cfg.name == "constant":
        return 1.0
    span = max(1, total_steps - warm)
    progress = min(1.0, max(0.0, (step - warm) / span))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine


def build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: SchedulerConfig, total_steps: int
) -> LambdaLR:
    total = cfg.total_steps or total_steps

    def factor(step: int) -> float:
        return lr_factor(step, cfg, total)

    return LambdaLR(optimizer, factor)
