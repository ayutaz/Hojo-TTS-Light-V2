"""Loss plugin protocol. The trainer knows nothing about TTS; the loss module does."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

import torch
from torch import nn

TOTAL_KEY = "total"


@runtime_checkable
class LossModule(Protocol):
    """``loss_fn(model, batch) -> {"total": scalar, "<term>": scalar, ...}``.

    - ``model`` is the model the trainer optimizes; under DDP it is the
      ``DistributedDataParallel`` wrapper (call its ``forward`` so gradients are synced,
      or use :func:`unwrap_model` for helpers that do not need gradients).
    - The call runs inside the trainer's autocast context; compute losses in fp32.
    - ``total`` is backpropagated; other keys are logged as ``loss/<key>`` (detached).
    - Randomness must come from the global torch RNG (its state is checkpointed).
    - Optional: ``batch_size(batch) -> int`` for samples/s accounting.
    """

    def __call__(self, model: nn.Module, batch: Any) -> Mapping[str, torch.Tensor]: ...


def unwrap_model(model: nn.Module) -> nn.Module:
    inner = model
    for _ in range(4):
        nxt = getattr(inner, "module", None)
        if not isinstance(nxt, nn.Module) or nxt is inner:
            break
        inner = nxt
    return inner


def validate_loss_output(out: Mapping[str, torch.Tensor]) -> torch.Tensor:
    if TOTAL_KEY not in out:
        raise KeyError(f"loss output must contain {TOTAL_KEY!r}; got {sorted(out)}")
    total = out[TOTAL_KEY]
    if not isinstance(total, torch.Tensor) or total.numel() != 1:
        raise ValueError("loss output 'total' must be a scalar tensor")
    return total.reshape(())
