"""Freeze / train / lr-multiplier assignment by parameter-name patterns."""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from hojo_jp.train.config import ParamsConfig


def match_name(name: str, pattern: str) -> bool:
    """fnmatch glob (``lm.*``) or full-match regex with a ``re:`` prefix."""
    if pattern.startswith("re:"):
        return re.fullmatch(pattern[3:], name) is not None
    return fnmatch.fnmatchcase(name, pattern)


def match_any(name: str, patterns: Iterable[str]) -> bool:
    return any(match_name(name, p) for p in patterns)


@dataclass
class RowScale:
    start: int
    end: int | None
    lr_scale: float


@dataclass
class ParamAssignment:
    name: str
    param: nn.Parameter
    trainable: bool
    lr_scale: float = 1.0
    weight_decay: float = 0.0
    row_scales: list[RowScale] = field(default_factory=list)
    # Absolute per-row lr multiplier (set by resolve_params when row rules exist).
    row_vector: torch.Tensor | None = None


def resolve_params(
    model: nn.Module, cfg: ParamsConfig, base_weight_decay: float
) -> list[ParamAssignment]:
    """Applies ``cfg.rules`` in order (later rules override). Raises on rules matching nothing."""
    named = list(model.named_parameters())
    out = [ParamAssignment(n, p, cfg.default_trainable, 1.0, base_weight_decay) for n, p in named]
    for idx, rule in enumerate(cfg.rules):
        hits = 0
        for a in out:
            if not match_any(a.name, rule.match):
                continue
            hits += 1
            if rule.rows is not None:
                if a.param.dim() == 0:
                    raise ValueError(f"rows rule on scalar parameter {a.name}")
                start, end = rule.rows
                assert rule.lr_scale is not None
                a.row_scales.append(RowScale(int(start or 0), end, float(rule.lr_scale)))
                continue
            if rule.trainable is not None:
                a.trainable = rule.trainable
            if rule.lr_scale is not None:
                a.lr_scale = float(rule.lr_scale)
            if rule.weight_decay is not None:
                a.weight_decay = float(rule.weight_decay)
        if hits == 0:
            raise ValueError(f"params.rules[{idx}] match {rule.match} hits no parameter")
    for a in out:
        if a.row_scales:
            a.row_vector = row_scale_vector(a)
            if a.lr_scale <= 0:
                # Optimizer group at lr x1; the row vector carries every row's multiplier.
                a.lr_scale = 1.0
    return out


def apply_trainable(model: nn.Module, assignments: Sequence[ParamAssignment]) -> None:
    del model
    for a in assignments:
        a.param.requires_grad_(a.trainable)


def build_param_groups(
    assignments: Sequence[ParamAssignment], base_lr: float
) -> list[dict[str, Any]]:
    """One optimizer group per (lr_scale, weight_decay). Each group keeps ``lr_scale``."""
    buckets: dict[tuple[float, float], dict[str, Any]] = {}
    for a in assignments:
        if not a.trainable:
            continue
        if a.lr_scale == 0.0:
            continue  # trainable with lr 0 behaves as frozen
        key = (a.lr_scale, a.weight_decay)
        group = buckets.get(key)
        if group is None:
            group = {
                "params": [],
                "param_names": [],
                "lr": base_lr * a.lr_scale,
                "lr_scale": a.lr_scale,
                "weight_decay": a.weight_decay,
                "name": f"lr_x{a.lr_scale:g}_wd{a.weight_decay:g}",
            }
            buckets[key] = group
        group["params"].append(a.param)
        group["param_names"].append(a.name)
    if not buckets:
        raise ValueError("no trainable parameters after applying params rules")
    return list(buckets.values())


def row_scale_vector(a: ParamAssignment) -> torch.Tensor | None:
    """Per-row effective lr multiplier (absolute, relative to base lr), or None."""
    if not a.row_scales:
        return None
    rows = a.param.shape[0]
    vec = torch.full((rows,), a.lr_scale, dtype=torch.float32)
    for rs in a.row_scales:
        vec[rs.start : rs.end] = rs.lr_scale
    return vec


class RowLrScaler:
    """Row-wise lr multipliers for one parameter (e.g. only new embedding rows at high lr).

    AdamW's step is linear in lr for a fixed optimizer state (both the Adam term and the
    decoupled weight decay are multiplied by lr), so rescaling the applied update of a row
    by ``row_scale / group_scale`` is exactly AdamW with that row's lr.
    """

    def __init__(self, items: list[tuple[nn.Parameter, torch.Tensor]]) -> None:
        self._items = items
        self._prev: list[torch.Tensor] = []

    @classmethod
    def from_assignments(cls, assignments: Sequence[ParamAssignment]) -> RowLrScaler | None:
        items: list[tuple[nn.Parameter, torch.Tensor]] = []
        for a in assignments:
            if a.row_vector is None or not a.trainable:
                continue
            items.append((a.param, a.row_vector / a.lr_scale))
        return cls(items) if items else None

    def zero_rows(self) -> dict[int, torch.Tensor]:
        """id(param) -> bool mask of rows that never move (scale 0)."""
        return {id(p): (factor == 0) for p, factor in self._items}

    @torch.no_grad()
    def before_step(self) -> None:
        self._prev = [p.detach().clone() for p, _ in self._items]

    @torch.no_grad()
    def after_step(self) -> None:
        for (p, factor), prev in zip(self._items, self._prev, strict=True):
            shape = (-1,) + (1,) * (p.dim() - 1)
            f = factor.to(device=p.device, dtype=torch.float32).view(shape)
            delta = p.detach().float() - prev.float()
            p.copy_((prev.float() + delta * f).to(p.dtype))
        self._prev = []


def set_eval_modules(model: nn.Module, patterns: Sequence[str]) -> list[str]:
    """Puts modules whose qualified name matches into eval(). Returns the matched names."""
    hit: list[str] = []
    if not patterns:
        return hit
    for name, module in model.named_modules():
        if name and match_any(name, patterns):
            module.eval()
            hit.append(name)
    return hit


def summarize(assignments: Sequence[ParamAssignment]) -> dict[str, int]:
    trainable = sum(a.param.numel() for a in assignments if a.trainable)
    total = sum(a.param.numel() for a in assignments)
    return {
        "params_total": total,
        "params_trainable": trainable,
        "params_frozen": total - trainable,
    }
