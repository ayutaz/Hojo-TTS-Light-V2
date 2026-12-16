"""Evaluation hooks (later: audio generation + CER). The trainer only provides the slot."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch
from torch import nn

from hojo_jp.train.precision import PrecisionPolicy


@dataclass
class EvalContext:
    step: int
    model: nn.Module  # unwrapped model, in eval() mode, under torch.no_grad()
    device: torch.device
    precision: PrecisionPolicy
    output_dir: Path  # <run>/eval/step-XXXXXXXX (created on demand by the hook)
    is_main_process: bool
    config: Mapping[str, Any]


class EvalHook(Protocol):
    """``hook(ctx) -> {"metric": value, ...} | None``; values are logged as ``eval/<metric>``.

    The trainer restores the RNG state afterwards, so hooks can sample freely without
    changing the training trajectory.
    """

    def __call__(self, ctx: EvalContext) -> Mapping[str, float] | None: ...
