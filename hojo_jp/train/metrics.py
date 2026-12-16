"""Per-module gradient norms, update ratios and parameter_moved_ratio."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import nn

from hojo_jp.train.params import match_any


class ModuleGroups:
    """Maps parameter names to report groups (first matching group wins).

    Without explicit groups, the top-level module name is the group (``lm``, ``vae_to_lm``...).
    """

    def __init__(self, groups: Mapping[str, Sequence[str]] | None = None) -> None:
        self.groups = dict(groups or {})

    def group_of(self, name: str) -> str:
        for group, patterns in self.groups.items():
            if match_any(name, patterns):
                return group
        if self.groups:
            return "other"
        return name.split(".", 1)[0]


def _trainable(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


@torch.no_grad()
def grad_norms_by_group(model: nn.Module, groups: ModuleGroups) -> dict[str, float]:
    sq: dict[str, torch.Tensor] = {}
    for name, p in _trainable(model):
        if p.grad is None:
            continue
        g = groups.group_of(name)
        val = p.grad.detach().float().pow(2).sum()
        sq[g] = sq[g] + val if g in sq else val
    if not sq:
        return {}
    keys = list(sq)
    values = torch.stack([sq[k].cpu() for k in keys]).sqrt().tolist()
    return {f"grad_norm/{k}": float(v) for k, v in zip(keys, values, strict=True)}


class UpdateTracker:
    """Snapshot trainable params before ``optimizer.step`` and measure the update.

    - ``update_ratio/<g>``: ||Δθ|| / ||θ|| (L2 over the group)
    - ``moved_ratio/<g>``: fraction of elements with |Δθ| > atol (parameter_moved_ratio).
      bf16 weights updated in place by AdamW typically show ~0.1 (CuteTTS-jp R-020).
    Rows that are frozen through a row lr rule (scale 0) are excluded from moved_ratio.
    """

    def __init__(
        self,
        groups: ModuleGroups,
        atol: float = 0.0,
        excluded_rows: Mapping[int, torch.Tensor] | None = None,
    ) -> None:
        self.groups = groups
        self.atol = atol
        self.excluded_rows = dict(excluded_rows or {})
        self._prev: list[tuple[str, nn.Parameter, torch.Tensor]] = []

    @torch.no_grad()
    def snapshot(self, model: nn.Module) -> None:
        self._prev = [(n, p, p.detach().clone()) for n, p in _trainable(model)]

    @property
    def active(self) -> bool:
        return bool(self._prev)

    @torch.no_grad()
    def compute(self) -> dict[str, float]:
        acc: dict[str, list[torch.Tensor]] = {}
        for name, p, prev in self._prev:
            g = self.groups.group_of(name)
            delta = p.detach().float() - prev.float()
            moved = delta.abs() > self.atol
            count = torch.tensor(float(p.numel()), device=delta.device)
            rows = self.excluded_rows.get(id(p))
            if rows is not None:
                keep = (~rows.to(delta.device)).view((-1,) + (1,) * (p.dim() - 1))
                moved = moved & keep
                count = keep.expand_as(delta).sum().float()
            stats = torch.stack(
                [delta.pow(2).sum(), prev.float().pow(2).sum(), moved.sum().float(), count]
            )
            if g in acc:
                acc[g][0] = acc[g][0] + stats
            else:
                acc[g] = [stats]
        self._prev = []
        out: dict[str, float] = {}
        for g, (stats,) in acc.items():
            d2, p2, moved_n, total = stats.cpu().tolist()
            out[f"update_ratio/{g}"] = (d2**0.5) / max(p2**0.5, 1e-12)
            if total > 0:
                out[f"moved_ratio/{g}"] = moved_n / total
        return out


class MovedRatioGuard:
    """Counts consecutive checks where a trainable group moved less than the threshold."""

    def __init__(self, min_ratio: float, patience: int, per_group: Mapping[str, float]) -> None:
        self.min_ratio = min_ratio
        self.patience = patience
        self.per_group = dict(per_group)
        self.strikes: dict[str, int] = {}

    def update(self, metrics: Mapping[str, float]) -> list[str]:
        """Returns the groups that have been below threshold for ``patience`` checks."""
        tripped = []
        for key, value in metrics.items():
            if not key.startswith("moved_ratio/"):
                continue
            g = key.split("/", 1)[1]
            threshold = self.per_group.get(g, self.min_ratio)
            if value < threshold:
                self.strikes[g] = self.strikes.get(g, 0) + 1
            else:
                self.strikes[g] = 0
            if self.strikes[g] >= self.patience:
                tripped.append(g)
        return tripped

    def state_dict(self) -> dict[str, int]:
        return dict(self.strikes)

    def load_state_dict(self, state: Mapping[str, int]) -> None:
        self.strikes = dict(state)
