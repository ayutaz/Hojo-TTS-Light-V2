"""moved_ratio counts only elements that received a gradient (sparse embedding rows)."""

from __future__ import annotations

import torch
from torch import nn

from hojo_jp.train.metrics import ModuleGroups, UpdateTracker


def _step(
    model: nn.Module, tokens: torch.Tensor, lr: float, weight_decay: float
) -> dict[str, float]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    tracker = UpdateTracker(ModuleGroups())
    model.zero_grad()
    model(tokens).pow(2).sum().backward()
    tracker.snapshot(model)
    opt.step()
    return tracker.compute()


def test_unused_embedding_rows_do_not_count_as_stalled() -> None:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Embedding(1000, 8))
    # only 10 of 1000 rows get a gradient; the other 990 do not move at all (old: 0.01)
    out = _step(model, torch.arange(10), lr=1e-3, weight_decay=0.0)
    assert out["moved_ratio/0"] == 1.0


def test_bf16_in_place_freeze_is_still_detected() -> None:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Embedding(50, 8)).to(torch.bfloat16)
    # every row has a gradient, but a tiny update vanishes in bf16 storage
    out = _step(model, torch.arange(50), lr=1e-6, weight_decay=0.0)
    assert out["moved_ratio/0"] < 0.5


def test_params_without_grad_are_skipped() -> None:
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    tracker = UpdateTracker(ModuleGroups())
    model[0](torch.ones(1, 4)).sum().backward()  # model[1] gets no grad at all
    tracker.snapshot(model)
    torch.optim.SGD(model.parameters(), lr=0.1).step()
    out = tracker.compute()
    assert out["moved_ratio/0"] == 1.0
    assert "moved_ratio/1" not in out
