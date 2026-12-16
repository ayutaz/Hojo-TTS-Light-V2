from __future__ import annotations

import pytest
import torch

from hojo_jp.train.config import OptimConfig, SchedulerConfig
from hojo_jp.train.optim import build_optimizer, build_scheduler, lr_factor


def _opt(**kw: object) -> torch.optim.AdamW:
    p = torch.nn.Parameter(torch.zeros(2))
    groups = [{"params": [p], "lr": 1e-3, "lr_scale": 1.0, "weight_decay": 0.01, "name": "g"}]
    return build_optimizer(groups, OptimConfig(**kw), torch.device("cpu"))  # type: ignore[arg-type]


def test_adamw_not_fused_on_cpu() -> None:
    opt = _opt()
    assert isinstance(opt, torch.optim.AdamW)
    assert not opt.defaults.get("fused")
    assert opt.defaults["betas"] == (0.9, 0.95)


def test_forcing_fused_on_cpu_is_error() -> None:
    with pytest.raises(ValueError, match="fused"):
        _opt(fused=True)


def test_warmup_then_cosine() -> None:
    cfg = SchedulerConfig(name="cosine", warmup_steps=10, min_lr_ratio=0.1)
    assert lr_factor(0, cfg, total_steps=110) == pytest.approx(0.1)
    assert lr_factor(9, cfg, total_steps=110) == pytest.approx(1.0)
    assert lr_factor(10, cfg, total_steps=110) == pytest.approx(1.0)
    assert lr_factor(60, cfg, total_steps=110) == pytest.approx(0.55)
    assert lr_factor(110, cfg, total_steps=110) == pytest.approx(0.1)
    assert lr_factor(500, cfg, total_steps=110) == pytest.approx(0.1)


def test_warmup_ratio_default_one_percent() -> None:
    cfg = SchedulerConfig()
    # 1% of 1000 = 10 warmup steps.
    assert lr_factor(4, cfg, total_steps=1000) == pytest.approx(0.5)


def test_constant_schedule() -> None:
    cfg = SchedulerConfig(name="constant", warmup_steps=0)
    assert lr_factor(0, cfg, total_steps=10) == 1.0
    assert lr_factor(9, cfg, total_steps=10) == 1.0


def test_scheduler_respects_group_scale() -> None:
    p1, p2 = torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))
    groups = [
        {"params": [p1], "lr": 1e-3, "lr_scale": 1.0, "weight_decay": 0.0, "name": "a"},
        {"params": [p2], "lr": 1e-2, "lr_scale": 10.0, "weight_decay": 0.0, "name": "b"},
    ]
    opt = build_optimizer(groups, OptimConfig(), torch.device("cpu"))
    sched = build_scheduler(opt, SchedulerConfig(warmup_steps=2), total_steps=10)
    assert [g["lr"] for g in opt.param_groups] == pytest.approx([5e-4, 5e-3])
    opt.step()
    sched.step()
    assert [g["lr"] for g in opt.param_groups] == pytest.approx([1e-3, 1e-2])
